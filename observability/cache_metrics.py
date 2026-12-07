# -*- coding: utf-8 -*-
"""
Prefix Cache 池化系统指标采集脚本 (layerwise 场景)
数据源 (均可通过命令行入参覆盖):
  - 池化系统 metric : http://141.61.81.111:7000/metrics   (memcache / mooncake)
  - vLLM metric     : http://141.61.81.111:8000/metrics

口径说明:
  - 池化命中率(实际复用) = vllm:external_prefix_cache_hits / queries
    (实际复用 token / 查询 token, 即消费侧看到的池化有效命中率)
  - 非 layerwise 下 connector 走 exist_key 探测 + get 读取; exist 探测为 key 级
    存活率, 其探测粒度随部署而变(实测两环境 1.44 / 0.14 次/token), 无法换算为
    token 级命中率且严重虚高, 故 exist 仅作"池内存活率"参考, 不再当命中率呈现
  - layerwise 场景(走 query 路径时): 命中率 = query_hit_keys / query_requests
  - 介质拆分(自适应): 非 layerwise 有 get 流量时 DRAM=get_hits_dram, SSD=get_hits_ssd;
    layerwise 走 query+GVA 直读(无 get), SSD 命中 ≈ rewarm 回暖次数, DRAM = query命中 - SSD
    分母统一为"命中总量"(get 成功读取 / query 命中), DRAM%+SSD% = 100%(介质构成口径)
  - rewarm 为后台回暖动作计数, 非 layerwise 下仅作参考

用法:
  python cache_metrics.py                                # 瞬时报表(累计值, 默认地址)
  python cache_metrics.py --window 60                    # 窗口模式: 首尾打点差值, 打一次后退出
  python cache_metrics.py --pool 141.61.81.111:7000 --vllm 141.61.81.111:8000
  python cache_metrics.py --pool-host 141.61.81.111 --pool-port 7000 \
                         --vllm-host 141.61.81.111 --vllm-port 8000
"""
import argparse
import re
import sys
import time

import requests

DEFAULT_POOL_HOST = "141.61.81.111"
DEFAULT_POOL_PORT = 7000
DEFAULT_VLLM_HOST = "141.61.81.111"
DEFAULT_VLLM_PORT = 8000

SAMPLE_RE = re.compile(r'^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(\{(?P<labels>[^}]*)\})?\s+(?P<value>[^\s]+)')

W = 104  # 报表总宽

COUNTER_KEYS = [
    "q_req", "q_hit", "q_nf", "exist_req", "exist_ok", "exist_nf",
    "get_req", "get_ok", "get_nf", "get_hits_dram", "get_hits_ssd",
    "rewarm", "rewarm_fail", "rewarm_bytes",
    "flush_blobs", "flush_bytes", "evict", "alloc", "alloc_fail",
    "ext_q", "ext_h", "loc_q", "loc_h",
]


# ---------------------------------------------------------------- 基础工具
def disp_width(s):
    w = 0
    for ch in s:
        w += 2 if ('\u4e00' <= ch <= '\u9fff' or '\u3000' <= ch <= '\u303f' or ch in '◆▣→±') else 1
    return w


def pad(s, width, align="left"):
    gap = width - disp_width(s)
    if gap <= 0:
        return s
    return " " * gap + s if align == "right" else s + " " * gap


def fmt_num(v):
    return "{:,}".format(int(round(v)))


def fmt_bytes(v):
    v = float(v)
    for unit in ['B', 'KB', 'MB', 'GB', 'TB', 'PB']:
        if v < 1024 or unit == 'PB':
            return "%.2f%s" % (v, unit)
        v /= 1024.0


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def bar(p, width=20):
    filled = int(round(p / 100.0 * width))
    return "[" + "#" * filled + "." * (width - filled) + "]"


def eng_name(lab):
    m = re.search(r'engine="([^"]+)"', lab)
    return m.group(1) if m else lab


def detect_scene(s):
    """根据计数器数据自动识别命中路径(无入参, 纯数据判断):
       layerwise 只走 query; 非 layerwise 走 exist+get; 两者兼有时以规模大者为主"""
    q, g = s["q_req"], s["get_req"]
    if q == 0 and g == 0:
        return "无请求"
    if q > 0 and g == 0:
        return "layerwise(query)"
    if g > 0 and q == 0:
        return "非layerwise(exist+get)"
    return "layerwise为主(query)" if q >= g else "非layerwise为主(get)"


def med_view(s):
    """介质拆分口径: 分母统一取'命中总量'(get 成功读取数 / query 命中 key 数),
       使 DRAM%+SSD% 恒为 100%(介质构成视角), layerwise 与非 layerwise 行为一致"""
    if s["get_req"] > 0:
        return "get", s["get_ok"]
    return "query", s["q_hit"]


# ---------------------------------------------------------------- 采集
def parse_metrics(text):
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        m = SAMPLE_RE.match(line)
        if not m:
            continue
        try:
            val = float(m.group('value'))
        except ValueError:
            continue
        out[(m.group('name'), m.group('labels') or '')] = val
    return out


def fetch(url, timeout=15):
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return parse_metrics(r.text)


def series(samples, name):
    return {lab: v for (n, lab), v in samples.items() if n == name}


def total_of(samples, name):
    return sum(series(samples, name).values())


def snapshot():
    t = time.time()
    pool = fetch(urls_arg["pool"])
    vllm = fetch(urls_arg["vllm"])
    return {"ts": t, "mc": pool, "vllm": vllm}


urls_arg = {}  # 运行期由 main() 填充


def build_stats(snap):
    """提取关注指标(累计值)"""
    mc, vllm = snap["mc"], snap["vllm"]

    def m(name):
        return total_of(mc, name)

    def v(name):
        return total_of(vllm, name)

    caps = series(mc, 'memcache_total_capacity_bytes')
    allocs = series(mc, 'memcache_allocated_bytes')

    s = {"ts": snap["ts"]}
    s["q_req"] = m('memcache_query_requests_total')
    s["q_hit"] = m('memcache_query_hit_keys_total')
    s["q_nf"] = m('memcache_query_not_found_total')
    s["exist_req"] = m('memcache_exist_key_requests_total')
    s["exist_ok"] = m('memcache_exist_key_successes_total')
    s["exist_nf"] = m('memcache_exist_key_not_found_total')
    s["get_req"] = m('memcache_get_requests_total')
    s["get_ok"] = m('memcache_get_successes_total')
    s["get_nf"] = m('memcache_get_not_found_total')
    s["rewarm"] = m('memcache_rewarm_total')
    s["rewarm_fail"] = m('memcache_rewarm_failed_total')
    s["rewarm_bytes"] = m('memcache_rewarm_bytes_total')
    s["rewarm_cur"] = m('memcache_rewarm_bytes_current')
    s["flush_blobs"] = m('memcache_flush_blobs_total')
    s["flush_bytes"] = m('memcache_flush_bytes_total')
    s["evict"] = m('memcache_evict_operations_total')
    s["alloc"] = m('memcache_alloc_requests_total')
    s["alloc_fail"] = m('memcache_alloc_failures_total')
    s["stored_keys"] = m('memcache_stored_keys')
    s["get_hits_dram"] = m('memcache_get_hits_dram_total')
    s["get_hits_ssd"] = m('memcache_get_hits_ssd_total')
    s["dram_cap"] = caps.get('medium="dram"', 0)
    s["dram_alloc"] = allocs.get('medium="dram"', 0)
    s["ssd_cap"] = caps.get('medium="ssd"', 0)
    s["ssd_alloc"] = allocs.get('medium="ssd"', 0)

    if s["get_req"] > 0:
        s["ssd_hit"] = s["get_hits_ssd"]
        s["dram_hit"] = s["get_hits_dram"]
    else:
        s["ssd_hit"] = max(s["rewarm"] - s["rewarm_fail"], 0)
        s["dram_hit"] = max(s["q_hit"] - s["ssd_hit"], 0)

    s["ext_q"] = v('vllm:external_prefix_cache_queries_total')
    s["ext_h"] = v('vllm:external_prefix_cache_hits_total')
    s["loc_q"] = v('vllm:prefix_cache_queries_total')
    s["loc_h"] = v('vllm:prefix_cache_hits_total')
    s["ext_q_by_eng"] = series(vllm, 'vllm:external_prefix_cache_queries_total')
    s["ext_h_by_eng"] = series(vllm, 'vllm:external_prefix_cache_hits_total')
    s["kv_usage"] = series(vllm, 'vllm:kv_cache_usage_perc')
    return s


def diff_stats(s0, s1):
    d = {"ts": s1["ts"], "win": s1["ts"] - s0["ts"], "reset": []}
    for k in COUNTER_KEYS:
        d0, d1 = s0.get(k, 0), s1.get(k, 0)
        delta = d1 - d0
        if delta < 0:
            delta = 0
            d["reset"].append(k)
        d[k] = delta
    if d["get_req"] > 0:
        d["ssd_hit"] = d["get_hits_ssd"]
        d["dram_hit"] = d["get_hits_dram"]
    else:
        d["ssd_hit"] = max(d["rewarm"] - d["rewarm_fail"], 0)
        d["dram_hit"] = max(d["q_hit"] - d["ssd_hit"], 0)
    d["dram_cap"] = s1["dram_cap"]
    d["dram_alloc"] = s1["dram_alloc"]
    d["ssd_cap"] = s1["ssd_cap"]
    d["ssd_alloc"] = s1["ssd_alloc"]
    d["stored_keys"] = s1["stored_keys"]
    d["rewarm_cur"] = s1["rewarm_cur"]
    d["kv_usage"] = s1["kv_usage"]
    d["ext_q_by_eng"] = {lab: max(s1["ext_q_by_eng"].get(lab, 0) - s0["ext_q_by_eng"].get(lab, 0), 0)
                         for lab in s1["ext_q_by_eng"]}
    d["ext_h_by_eng"] = {lab: max(s1["ext_h_by_eng"].get(lab, 0) - s0["ext_h_by_eng"].get(lab, 0), 0)
                         for lab in s1["ext_h_by_eng"]}
    return d


# ---------------------------------------------------------------- 报表
def print_overview(s):
    """总览: 池化命中率 + DRAM/SSD 分介质命中 + vLLM 两侧命中率 (兼容 layerwise/非layerwise)"""
    ext_rate = pct(s["ext_h"], s["ext_q"])
    loc_rate = pct(s["loc_h"], s["loc_q"])
    if s["ext_q"] > 0:
        pool_rate = ext_rate
        pool_name = "池化命中率(实际复用)"
    elif s["q_req"] > 0:
        pool_rate = pct(s["q_hit"], s["q_req"])
        pool_name = "池化命中率(query·layerwise)"
    else:
        pool_rate, pool_name = 0.0, "池化命中率(无请求)"
    med_name, med_denom = med_view(s)
    dram_rate = pct(s["dram_hit"], med_denom)
    ssd_rate = pct(s["ssd_hit"], med_denom)
    print("")
    print("  ▣ 总览 (命中率)")
    print("  " + "─" * (W - 4))
    print("  " + pad(pool_name, 26) + pad("%.2f%%" % pool_rate, 10, "right") + "  " + bar(pool_rate, 20))
    print("  " + pad("├ DRAM 命中(%s)" % med_name, 26) + pad("%.2f%%" % dram_rate, 10, "right") + "  " + bar(dram_rate, 20)
          + "   %s/%s 次" % (fmt_num(s["dram_hit"]), fmt_num(med_denom)))
    print("  " + pad("└ SSD 命中(%s)" % med_name, 26) + pad("%.2f%%" % ssd_rate, 10, "right") + "  " + bar(ssd_rate, 20)
          + "   %s/%s 次" % (fmt_num(s["ssd_hit"]), fmt_num(med_denom)))
    print("  " + pad("vLLM HBM 本地命中率", 26) + pad("%.2f%%" % loc_rate, 10, "right") + "  " + bar(loc_rate, 20))
    print("  " + pad("vLLM 外部(池化)命中率", 26) + pad("%.2f%%" % ext_rate, 10, "right") + "  " + bar(ext_rate, 20))


def print_window_report(d):
    win = d["win"] or 1
    print("")
    print("═" * W)
    print("  ❖ Prefix Cache 池化系统 · 窗口增量统计    窗口: %s → %s  (%.0fs)"
          % (time.strftime("%H:%M:%S", time.localtime(d["ts"] - win)),
             time.strftime("%H:%M:%S", time.localtime(d["ts"])), win))
    print("═" * W)
    if d["reset"]:
        print("  [!] 计数器回退(可能重启), 已按0处理: %s" % ", ".join(d["reset"]))

    # ---- 总览 ----
    print_overview(d)
    if (d["q_req"] + d["exist_req"] + d["get_req"] + d["ext_q"] + d["loc_q"]) == 0:
        print("  [!] 窗口内无任何新请求(各计数器零增量), 当前系统空闲; 上方累计大数均为历史值")

    # ---- 池化系统 详细 ----
    print("")
    print("  ▣ 来源一: memcache/mooncake 池化系统   (%s)" % urls_arg["pool"])
    print("  " + "─" * (W - 4))
    scene = detect_scene(d)
    med_name, med_denom = med_view(d)
    ex_rate = pct(d["exist_ok"], d["exist_req"])
    get_rate = pct(d["get_ok"], d["get_req"])
    q_rate = pct(d["q_hit"], d["q_req"])
    print("  " + pad("命中场景", 26) + pad(scene, 20, "right"))
    print("  " + pad("query 命中率", 26) + pad("%.2f%%" % q_rate, 12, "right")
          + "   命中 %s / 查询 %s / 未命中 %s" % (fmt_num(d["q_hit"]), fmt_num(d["q_req"]), fmt_num(d["q_nf"])))
    print("  " + pad("exist 探测存活率", 26) + pad("%.2f%%" % ex_rate, 12, "right")
          + "   命中 %s / 探测 %s / 未找到 %s" % (fmt_num(d["exist_ok"]), fmt_num(d["exist_req"]), fmt_num(d["exist_nf"])))
    print("  " + pad("get 读取命中率", 26) + pad("%.2f%%" % get_rate, 12, "right")
          + "   命中 %s / 读取 %s" % (fmt_num(d["get_ok"]), fmt_num(d["get_req"])))
    print("  " + pad("DRAM 命中率(%s)" % med_name, 26) + pad("%.2f%%" % pct(d["dram_hit"], med_denom), 12, "right")
          + "   命中 %s" % fmt_num(d["dram_hit"]))
    print("  " + pad("SSD 命中率(%s)" % med_name, 26) + pad("%.2f%%" % pct(d["ssd_hit"], med_denom), 12, "right")
          + "   命中 %s   回暖 %s" % (fmt_num(d["ssd_hit"]), fmt_bytes(d["rewarm_bytes"])))
    print("  " + pad("alloc 成功/失败", 26) + pad("%s / %s" % (fmt_num(d["alloc"]), fmt_num(d["alloc_fail"])), 12, "right"))
    print("  " + pad("flush 次数/流量", 26) + pad("%s / %s" % (fmt_num(d["flush_blobs"]), fmt_bytes(d["flush_bytes"])), 12, "right"))
    print("  " + pad("淘汰次数", 26) + pad(fmt_num(d["evict"]), 12, "right"))
    print("  " + pad("存储对象数(快照)", 26) + pad(fmt_num(d["stored_keys"]), 12, "right"))
    print("  " + pad("DRAM 容量占用", 26) + pad("%.1f%%" % pct(d["dram_alloc"], d["dram_cap"]), 12, "right")
          + "   %s / %s" % (fmt_bytes(d["dram_alloc"]), fmt_bytes(d["dram_cap"])))
    print("  " + pad("SSD 容量占用", 26) + pad("%.1f%%" % pct(d["ssd_alloc"], d["ssd_cap"]), 12, "right")
          + "   %s / %s" % (fmt_bytes(d["ssd_alloc"]), fmt_bytes(d["ssd_cap"])))
    print("  " + pad("回暖进行中", 26) + pad(fmt_bytes(d["rewarm_cur"]), 12, "right"))

    # ---- vllm 详细 ----
    print("")
    print("  ▣ 来源二: vLLM 推理引擎      (%s)" % urls_arg["vllm"])
    print("  " + "─" * (W - 4))
    ext_rate = pct(d["ext_h"], d["ext_q"])
    loc_rate = pct(d["loc_h"], d["loc_q"])
    print("  " + pad("HBM 本地前缀缓存命中率", 26) + pad("%.2f%%" % loc_rate, 12, "right")
          + "   命中 %s / 查询 %s (tokens)" % (fmt_num(d["loc_h"]), fmt_num(d["loc_q"])))
    print("  " + pad("外部(池化)前缀缓存命中率", 26) + pad("%.2f%%" % ext_rate, 12, "right")
          + "   命中 %s / 查询 %s (tokens)" % (fmt_num(d["ext_h"]), fmt_num(d["ext_q"])))
    print("  [分 engine 外部命中率]")
    for lab in sorted(d["ext_q_by_eng"]):
        eng = eng_name(lab)
        q = d["ext_q_by_eng"][lab]
        h = d["ext_h_by_eng"].get(lab, 0)
        print("    engine %s  命中率 %6.2f%%  查询 %s  命中 %s" % (eng, pct(h, q), fmt_num(q), fmt_num(h)))
    print("  [KV Cache 使用率快照]")
    for lab, v in sorted(d["kv_usage"].items()):
        print("    engine %s  %5.1f%%  %s" % (eng_name(lab), v * 100, bar(v * 100, 24)))
    print("═" * W)


def print_instant_report(s1):
    print("═" * W)
    print("  ❖ Prefix Cache 池化系统 · 瞬时累计报表    时间: %s"
          % time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(s1["ts"])))
    print("═" * W)

    # ---- 总览 ----
    print_overview(s1)

    # ---- 池化系统 详细 ----
    print("")
    print("  ▣ 来源一: memcache/mooncake 池化系统   (%s)" % urls_arg["pool"])
    print("  " + "─" * (W - 4))
    scene = detect_scene(s1)
    med_name, med_denom = med_view(s1)
    ex_rate = pct(s1["exist_ok"], s1["exist_req"])
    get_rate = pct(s1["get_ok"], s1["get_req"])
    q_rate = pct(s1["q_hit"], s1["q_req"])
    print("  " + pad("命中场景", 26) + pad(scene, 20, "right"))
    print("  " + pad("query 命中率", 26) + pad("%.2f%%" % q_rate, 12, "right")
          + "   命中 %s / 查询 %s / 未命中 %s" % (fmt_num(s1["q_hit"]), fmt_num(s1["q_req"]), fmt_num(s1["q_nf"])))
    print("  " + pad("exist 探测存活率", 26) + pad("%.2f%%" % ex_rate, 12, "right")
          + "   命中 %s / 探测 %s / 未找到 %s" % (fmt_num(s1["exist_ok"]), fmt_num(s1["exist_req"]), fmt_num(s1["exist_nf"])))
    print("  " + pad("get 读取命中率", 26) + pad("%.2f%%" % get_rate, 12, "right")
          + "   命中 %s / 读取 %s" % (fmt_num(s1["get_ok"]), fmt_num(s1["get_req"])))
    print("  " + pad("DRAM 命中率(%s)" % med_name, 26) + pad("%.2f%%" % pct(s1["dram_hit"], med_denom), 12, "right")
          + "   命中 %s" % fmt_num(s1["dram_hit"]))
    print("  " + pad("SSD 命中率(%s)" % med_name, 26) + pad("%.2f%%" % pct(s1["ssd_hit"], med_denom), 12, "right")
          + "   命中 %s  回暖累计 %s" % (fmt_num(s1["ssd_hit"]), fmt_bytes(s1["rewarm_bytes"])))
    print("  " + pad("alloc 成功/失败", 26) + pad("%s / %s" % (fmt_num(s1["alloc"]), fmt_num(s1["alloc_fail"])), 12, "right"))
    print("  " + pad("flush 次数/流量", 26) + pad("%s / %s" % (fmt_num(s1["flush_blobs"]), fmt_bytes(s1["flush_bytes"])), 12, "right"))
    print("  " + pad("淘汰次数", 26) + pad(fmt_num(s1["evict"]), 12, "right"))
    print("  " + pad("存储对象数", 26) + pad(fmt_num(s1["stored_keys"]), 12, "right"))
    print("  " + pad("DRAM 容量占用", 26) + pad("%.1f%%" % pct(s1["dram_alloc"], s1["dram_cap"]), 12, "right")
          + "   %s / %s" % (fmt_bytes(s1["dram_alloc"]), fmt_bytes(s1["dram_cap"])))
    print("  " + pad("SSD 容量占用", 26) + pad("%.1f%%" % pct(s1["ssd_alloc"], s1["ssd_cap"]), 12, "right")
          + "   %s / %s" % (fmt_bytes(s1["ssd_alloc"]), fmt_bytes(s1["ssd_cap"])))
    print("  " + pad("回暖进行中", 26) + pad(fmt_bytes(s1["rewarm_cur"]), 12, "right"))

    # ---- vllm 详细 ----
    print("")
    print("  ▣ 来源二: vLLM 推理引擎      (%s)" % urls_arg["vllm"])
    print("  " + "─" * (W - 4))
    ext_rate = pct(s1["ext_h"], s1["ext_q"])
    loc_rate = pct(s1["loc_h"], s1["loc_q"])
    print("  " + pad("HBM 本地前缀缓存命中率", 26) + pad("%.2f%%" % loc_rate, 12, "right")
          + "   命中 %s / 查询 %s (tokens)" % (fmt_num(s1["loc_h"]), fmt_num(s1["loc_q"])))
    print("  " + pad("外部(池化)前缀缓存命中率", 26) + pad("%.2f%%" % ext_rate, 12, "right")
          + "   命中 %s / 查询 %s (tokens)" % (fmt_num(s1["ext_h"]), fmt_num(s1["ext_q"])))
    print("  [分 engine 外部命中率]")
    for lab in sorted(s1["ext_q_by_eng"]):
        eng = eng_name(lab)
        q = s1["ext_q_by_eng"][lab]
        h = s1["ext_h_by_eng"].get(lab, 0)
        print("    engine %s  命中率 %6.2f%%  查询 %s  命中 %s" % (eng, pct(h, q), fmt_num(q), fmt_num(h)))
    print("═" * W)


# ---------------------------------------------------------------- 预留: mooncake
def build_stats_mooncake(snap):
    """mooncake 池化系统指标提取 (预留, 待 mooncake metric 接入后对齐指标名)"""
    # mooncake 的 metrics 暴露形如:
    #   mooncake_store_get_hits_total / mooncake_store_put_... 等
    # 接入时在此解析并返回与 build_stats 同构的 dict 即可复用报表
    raise NotImplementedError("mooncake 指标尚未接入")


def run_window_once(window_s):
    """窗口模式: 开始打点 -> 等待窗口 -> 结束打点 -> 输出增量报表 -> 退出"""
    print("窗口模式: 打点开始(%s), 等待 %gs 后结束打点并输出统计..."
          % (time.strftime("%H:%M:%S"), window_s))
    prev = build_stats(snapshot())
    time.sleep(window_s)
    cur = build_stats(snapshot())
    print_window_report(diff_stats(prev, cur))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--window', type=int, default=0, help='窗口秒数(如60), 打点一次后退出')
    ap.add_argument('--loop', type=int, default=0, help='瞬时报表刷新间隔秒数')
    ap.add_argument('--pool', default=None, help='池化系统地址 host:port (memcache/mooncake)')
    ap.add_argument('--vllm', default=None, help='vLLM 地址 host:port')
    ap.add_argument('--pool-host', default=None, help='池化系统主机(与--pool二选一)')
    ap.add_argument('--pool-port', type=int, default=None, help='池化系统端口')
    ap.add_argument('--vllm-host', default=None, help='vLLM 主机')
    ap.add_argument('--vllm-port', type=int, default=None, help='vLLM端口')
    args = ap.parse_args()

    pool_host = args.pool_host or DEFAULT_POOL_HOST
    pool_port = args.pool_port or DEFAULT_POOL_PORT
    vllm_host = args.vllm_host or DEFAULT_VLLM_HOST
    vllm_port = args.vllm_port or DEFAULT_VLLM_PORT
    if args.pool:
        if ':' in args.pool:
            h, p = args.pool.rsplit(':', 1)
            pool_host, pool_port = h, int(p)
        else:
            pool_host, pool_port = args.pool, DEFAULT_POOL_PORT
    if args.vllm:
        if ':' in args.vllm:
            h, p = args.vllm.rsplit(':', 1)
            vllm_host, vllm_port = h, int(p)
        else:
            vllm_host, vllm_port = args.vllm, DEFAULT_VLLM_PORT
    urls_arg["pool"] = "http://%s:%s/metrics" % (pool_host, pool_port)
    urls_arg["vllm"] = "http://%s:%s/metrics" % (vllm_host, vllm_port)

    try:
        if args.window > 0:
            run_window_once(args.window)
        elif args.loop > 0:
            while True:
                try:
                    print_instant_report(build_stats(snapshot()))
                except Exception as e:
                    print("[!] 采集失败: %s: %s" % (type(e).__name__, e))
                time.sleep(args.loop)
        else:
            print_instant_report(build_stats(snapshot()))
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == '__main__':
    main()

