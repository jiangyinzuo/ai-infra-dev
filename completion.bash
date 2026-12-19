# 在 ~/.bashrc 中 source；合并 WSL 和 Windows SSH Host，供 ssh2 和相关工具补全。
_ssh_usg_complete() {
    local current=${COMP_WORDS[COMP_CWORD]} prefix= host line alias profile
    local config=${_ssh_usg_config:-} words=() configs=("$@")
    COMPREPLY=()
    [[ $current != -* ]] || return 0
    if [[ $current == *@* ]]; then
        prefix=${current%@*}@
        current=${current##*@}
    fi
    if [[ -z $config ]]; then
        profile=$(cmd.exe /d /c 'chcp 65001 >nul & echo %USERPROFILE%' 2>/dev/null) || profile=
        profile=${profile//$'\r'/}
        if [[ -n $profile ]]; then
            config=$(wslpath -u "$profile\\.ssh\\config" 2>/dev/null) || config=
        fi
        _ssh_usg_config=$config
    fi
    [[ -z $config ]] || configs+=("$config")
    for config in "${configs[@]}"; do
    [[ -r $config ]] || continue
    while IFS= read -r line || [[ -n $line ]]; do
        line=${line%$'\r'}
        line=${line%%#*}
        if [[ $line =~ ^[[:space:]]*[Hh][Oo][Ss][Tt]([[:space:]]*=[[:space:]]*|[[:space:]]+)(.*)$ ]]; then
            read -r -a words <<< "${BASH_REMATCH[2]}"
            for alias in "${words[@]}"; do
                alias=${alias#\"}; alias=${alias%\"}
                alias=${alias#\'}; alias=${alias%\'}
                [[ $alias =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.:-]*$ ]] || continue
                [[ $alias == "$current"* ]] || continue
                host=$prefix$alias
                [[ " ${COMPREPLY[*]} " == *" $host "* ]] || COMPREPLY+=("$host")
            done
        fi
    done < "$config"
    done
    return 0
}
_ssh2_complete() {
    _ssh_usg_complete "$HOME/.ssh/config"
    local current=${COMP_WORDS[COMP_CWORD]}
    if [[ $current != *@* && jiangyinzuo@ == "$current"* ]]; then
        COMPREPLY+=(jiangyinzuo@)
        compopt -o nospace 2>/dev/null || true
    fi
}
complete -F _ssh2_complete ssh2


_ssh_completion_dir="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/ssh" && pwd)"

# 候选值逐个匹配，保留路径中的空格。
_complete_values() {
    local value
    COMPREPLY=()
    for value in "$@"; do
        [[ $value != "${COMP_WORDS[COMP_CWORD]}"* ]] || COMPREPLY+=("$value")
    done
}

_complete_directories() {
    mapfile -t COMPREPLY < <(compgen -d -- "${COMP_WORDS[COMP_CWORD]}")
    compopt -o filenames +o default +o bashdefault 2>/dev/null || true
}

_profile_cli_complete() {
    local profile=$1 current=${COMP_WORDS[COMP_CWORD]} previous=${COMP_WORDS[COMP_CWORD-1]}
    local group
    local -a options=(-h --help --group --host-glob)
    case $profile in
        createuser) options+=(--apply --check --workers) ;;
        npu-top) options+=(-i --inventory --containers -f --forks --limit --become) ;;
        *) COMPREPLY=(); return ;;
    esac
    COMPREPLY=()
    case $previous in
        --group)
            while IFS= read -r group; do
                [[ $group != "$current"* ]] || COMPREPLY+=("$group")
            done < <(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); from ssh_common.config import HOST_GROUPS; print("\n".join(HOST_GROUPS))' "$_ssh_completion_dir" 2>/dev/null)
            ;;
        --host-glob|--limit|-l) _ssh_usg_complete "$HOME/.ssh/config" ;;
        -i|--inventory)
            mapfile -t COMPREPLY < <(compgen -f -- "$current")
            compopt -o filenames
            ;;
        --workers|-f|--forks|-e|--extra-vars) return ;;
        *) _complete_values "${options[@]}" ;;
    esac
}
_container_dev_complete() {
    local current=${COMP_WORDS[COMP_CWORD]} previous=${COMP_WORDS[COMP_CWORD-1]}
    local start=${_cli_completion_start:-1} group= action= word i
    local -a options=(-h --help)
    COMPREPLY=()
    for ((i=start; i<COMP_CWORD; i++)); do
        word=${COMP_WORDS[i]}
        case $word in
            --no-hints|-h|--help) continue ;;
            -*) break ;;
        esac
        if [[ -z $group ]]; then group=$word; else action=$word; break; fi
    done
    if [[ -z $group ]]; then
        _complete_values -h --help --no-hints git-repo binaries containers images models sync-all checkhealth
        return
    fi
    case $group in
        binaries|containers|images|git-repo|models)
            if [[ -z $action ]]; then
                case $group in
                    binaries) _complete_values -h --help download extract sync install-bindfs ;;
                    containers) _complete_values -h --help create recover-and-start delete ls ;;
                    images) _complete_values -h --help download upload ls nightly ;;
                    git-repo) _complete_values -h --help update ;;
                    models) _complete_values -h --help discovery fetch upload ;;
                esac
                return
            fi ;;
        sync-all) options+=(--jobs --prune) ;;
        checkhealth) ;;
        *) return ;;
    esac
    if [[ $group:$action != images:nightly ]]; then
        options+=(--host)
    fi
    case $group:$action in
        git-repo:update) options+=(--debug --pull-from-github --with-vllm-ascend --ai-infra-dev-only) ;;
        sync-all:) options+=(--pull-from-github) ;;
        binaries:download) options+=(--lock --output --repos --jobs --prune) ;;
        binaries:extract) options+=(--output --jobs) ;;
        binaries:sync) options+=(--apply --dry-run --prune) ;;
        containers:create) options+=(--image --no-bindfs --share --test-home --npu-platform) ;;
        containers:recover-and-start) options+=(--name) ;;
        containers:delete) options+=(--name --keep-bindfs --cleanup-bindfs --yes) ;;
        images:upload) options+=(--archive) ;;
        images:nightly) options+=(--json) ;;
        containers:ls) options+=(--json) ;;
        models:discovery) options+=(--root --json --timeout) ;;
        models:fetch) options+=(--root --model --output --timeout) ;;
        models:upload) options+=(--root --model --timeout) ;;
    esac
    case $previous in
        --host)
            _ssh_usg_complete "$HOME/.ssh/config"
            [[ localhost != "$current"* || " ${COMPREPLY[*]} " == *' localhost '* ]] || COMPREPLY+=(localhost)
            ;;
        --npu-platform) _complete_values a2 a3 a5 ;;
        --lock|--output|--repos|--share|--test-home|--root)
            mapfile -t COMPREPLY < <(compgen -f -- "$current")
            compopt -o filenames 2>/dev/null || true
            ;;
        --archive)
            [[ $group:$action == images:upload ]] || return
            local archive candidate value
            for archive in "$_ssh_completion_dir"/container-dev/devtools/containers/{vllm-ascend*,nightly-*,v[0-9]*,qwen*}; do
                [[ -f $archive ]] || continue
                candidate=${archive##*/}
                if [[ $candidate == "$current"* || $archive == "$current"* ]]; then
                    value=$archive
                    # Insert shell quoting ourselves; escape embedded single quotes.
                    value=${value//\'/\'\\\'\'}
                    COMPREPLY+=("'$value'")
                fi
            done
            compopt -o noquote +o filenames 2>/dev/null || true ;;
        --jobs|--image|--name|--timeout|--model) return ;;
        *) _complete_values "${options[@]}" ;;
    esac
}

_complete_ascend_worktrees() {
    local current=${COMP_WORDS[COMP_CWORD]}
    local base=${_cli_completion_command:-${COMP_WORDS[0]}} workspace entry name
    base=${base%/}
    [[ $base != '~/'* ]] || base=$HOME/${base:2}
    base=${base%/__main__.py}
    workspace=$(CDPATH= cd -- "$base/../vllm-ascend-workspace" 2>/dev/null && pwd -P) || return
    while IFS= read -r -d '' entry; do
        [[ $entry == "worktree $workspace/"* ]] || continue
        name=${entry#"worktree $workspace/"}
        [[ $name == "$current"* && $name != */* && -f $workspace/$name/.git ]] && COMPREPLY+=("$name")
    done < <(git -C "$workspace/vllm-ascend" worktree list --porcelain -z 2>/dev/null)
    compopt -o filenames 2>/dev/null || true
}

_complete_experiment_manifests() {
    local current=${COMP_WORDS[COMP_CWORD]}
    local base=${_cli_completion_command:-${COMP_WORDS[0]}} manifests_dir file rel name item existing
    local -a manifest_matches=() local_matches=()
    local has_space=0 seen
    base=${base%/}
    [[ $base != '~/'* ]] || base=$HOME/${base:2}
    base=${base%/__main__.py}
    if [[ $base == . ]]; then
        manifests_dir=experiment/configs/manifests
    else
        manifests_dir=$base/experiment/configs/manifests
    fi
    COMPREPLY=()
    if [[ -d $manifests_dir && $current != /* && $current != ./* && $current != ../* && $current != '~/'* ]]; then
        while IFS= read -r -d '' file; do
            rel=${file#"$manifests_dir"/}
            name=${file##*/}
            if [[ -z $current || ( $current == "$manifests_dir"* && $file == "$current"* ) || $rel == "$current"* || $name == "$current"* ]]; then
                manifest_matches+=("$file")
                [[ $file != *[[:space:]]* ]] || has_space=1
            fi
        done < <(find "$manifests_dir" -type f -name '*.pkl' -print0 2>/dev/null | LC_ALL=C sort -z)
    fi
    if ((${#manifest_matches[@]} > 0)) && [[ -z $current || $current == "$manifests_dir" || $current == "$manifests_dir/"* ]]; then
        COMPREPLY=("${manifest_matches[@]}")
        if ((has_space)); then
            compopt -o filenames 2>/dev/null || true
        else
            compopt +o filenames 2>/dev/null || true
        fi
        return
    fi
    COMPREPLY=("${manifest_matches[@]}")
    mapfile -t local_matches < <(compgen -f -X '!*.pkl' -- "$current"; compgen -d -- "$current")
    for item in "${local_matches[@]}"; do
        [[ -n $item ]] || continue
        seen=0
        for existing in "${COMPREPLY[@]}"; do
            if [[ $existing == "$item" ]]; then
                seen=1
                break
            fi
        done
        ((seen)) || COMPREPLY+=("$item")
    done
    if ((${#local_matches[@]} == 0 && ${#manifest_matches[@]} > 0 && !has_space)); then
        compopt +o filenames 2>/dev/null || true
    else
        compopt -o filenames 2>/dev/null || true
    fi
}

_build_complete() {
    local start=${_cli_completion_start:-1} current=${COMP_WORDS[COMP_CWORD]}
    local resource=${COMP_WORDS[start]:-} previous=${COMP_WORDS[COMP_CWORD-1]}
    COMPREPLY=()
    if ((COMP_CWORD == start)); then
        _complete_values -h --help vllm vllm-ascend vllm-dev repo-update experiment aisbench
    elif [[ $resource == repo-update ]]; then
        local target=${COMP_WORDS[start+1]:-}
        if ((COMP_CWORD == start + 1)); then
            _complete_values -h --help all vllm-ascend vllm-ascend-worktree
        elif [[ $previous == --host ]]; then
            _ssh_usg_complete "$HOME/.ssh/config"
            [[ $target == vllm-ascend-worktree || localhost != "$current"* ]] || COMPREPLY+=(localhost)
        elif [[ $target == vllm-ascend-worktree ]]; then
            if [[ $previous == --worktree ]]; then
                _complete_ascend_worktrees
            elif [[ $previous == --remote-home || $previous == --container || $previous == --replace-head ]]; then
                return
            else
                _complete_values -h --help --host --worktree --force --replace-head --container --remote-home
            fi
        else
            _complete_values -h --help --host --pull-from-github
        fi
    elif [[ $resource == aisbench ]]; then
        local action=${COMP_WORDS[start+1]:-}
        if ((COMP_CWORD == start + 1)); then
            _complete_values -h --help -- prepare run summary
        elif [[ $previous == --plan ]]; then
            mapfile -t COMPREPLY < <(compgen -f -X '!*.pkl' -- "$current"; compgen -d -- "$current")
            compopt -o filenames 2>/dev/null || true
        elif [[ $action == -- || $previous == --output || $previous == --dataset-cache || $previous == --path || $previous == --source || $previous == --model || $previous == --*-config || ( $previous == "$action" && $action != run && $current != -* ) ]]; then
            mapfile -t COMPREPLY < <(compgen -f -- "$current")
            compopt -o filenames 2>/dev/null || true
        elif [[ $previous != --host-ip && $previous != --host-port && $previous != --model-name && $previous != --group ]]; then
            case $action in
                prepare) _complete_values -h --help --output --source --model --dry-run ;;
                run) _complete_values -h --help --plan --perf-config --accuracy-config --concurrency --host-ip --host-port --model-name --path --dataset-cache --output --group --dry-run ;;
                summary) _complete_values -h --help --output --recover ;;
            esac
        fi
    elif [[ $resource == experiment ]]; then
        local action=${COMP_WORDS[start+1]:-}
        if ((COMP_CWORD == start + 1)); then
            _complete_values -h --help run return-time status inspect
            return
        fi
        if [[ $action == status ]]; then
            case $previous in
                --mode) _complete_values auto accuracy perf serve ;;
                --unit|--stage|--total|--target-correct|--start|--at|--previous-at) return ;;
                *)
                    if [[ $previous == --previous || $current != -* ]]; then
                        mapfile -t COMPREPLY < <(compgen -f -- "$current")
                        compopt -o filenames 2>/dev/null || true
                    else
                        _complete_values -h --help -a --all --mode --stage --unit --system --total --target-correct --start --at --previous --previous-at
                    fi ;;
            esac
            return
        fi
        case $previous in
            --config) _complete_experiment_manifests ;;
            --worktree) _complete_ascend_worktrees ;;
            --coordinator) _complete_values example-proxy mindie-motor-coord ;;
            --evidence|--runtime-dir|--reuse) _complete_directories ;;
            --step|--group|--stage|--at|--return-at) return ;;
            *)
                case $action in
                    run) _complete_values -h --help --config --worktree --coordinator --npu-not-ready --runtime-dir --step --group --stage --reuse --serve-only --startup-only --allow-low-activity-processes --return-at ;;
                    inspect) _complete_values -h --help --config --worktree --coordinator --evidence --group ;;
                    return-time)
                        if [[ $previous == return-time && $current != -* ]]; then
                            _complete_directories
                        else
                            _complete_values -h --help --at
                        fi ;;
                esac
                ;;
        esac
    elif ((COMP_CWORD == start + 1)); then
        case $resource in
            vllm) _complete_values -h --help install serve ;;
            vllm-ascend) _complete_values -h --help install serve ;;
            vllm-dev) _complete_values -h --help install ;;
        esac
    elif [[ ( $resource == vllm || $resource == vllm-ascend ) && ${COMP_WORDS[start+1]:-} == serve && $previous == --config ]]; then
        local candidate
        while IFS= read -r candidate; do
            [[ $candidate == *.pkl || -d $candidate ]] && COMPREPLY+=("$candidate")
        done < <(compgen -f -- "$current")
        compopt -o filenames +o default +o bashdefault 2>/dev/null || true
    else
        case $previous in
            --host) _ssh_usg_complete "$HOME/.ssh/config" ;;
            --container|--devices) return ;;
            --model|--worktree) mapfile -t COMPREPLY < <(compgen -d -- "$current"); compopt -o filenames 2>/dev/null || true ;;
            *)
                if [[ ( $resource == vllm || $resource == vllm-ascend ) && ${COMP_WORDS[start+1]:-} == serve ]]; then
                    _complete_values -h --help stop status show-log --host --container --model --devices --config
                elif [[ $resource == vllm && ${COMP_WORDS[start+1]:-} == install ]]; then
                    _complete_values -h --help --worktree
                elif [[ $resource == vllm-ascend && ${COMP_WORDS[start+1]:-} == install ]]; then
                    _complete_values -h --help --host --container --compile-ops --remove-csrc-build --worktree
                elif [[ $resource == vllm-dev && ${COMP_WORDS[start+1]:-} == install ]]; then
                    _complete_values -h --help --host --container
                fi ;;
        esac
    fi
}

_npu_top_complete() {
    local start=${_cli_completion_start:-1} action=${COMP_WORDS[${_cli_completion_start:-1}]:-}
    COMPREPLY=()
    if ((COMP_CWORD == start)); then
        _complete_values -h --help query watch
    elif [[ $action == query ]]; then
        _profile_cli_complete npu-top
    elif [[ $action == watch ]]; then
        case ${COMP_WORDS[COMP_CWORD-1]} in
            --host) _ssh_usg_complete "$HOME/.ssh/config" ;;
            --below|--minutes|--interval|--cards-per-host) return ;;
            *) _complete_values -h --help --host --below --minutes --interval --cards-per-host ;;
        esac
    fi
}

_bmc_complete() {
    local start=${_cli_completion_start:-1} current=${COMP_WORDS[COMP_CWORD]}
    local prev=${COMP_WORDS[COMP_CWORD-1]} i word subcmd= host_seen=0
    COMPREPLY=()
    case $prev in
        -u|--user|-p|--password|--timeout|-n|--count|--ssh-bin|--wait-timeout|--wait-interval|--initial-delay|--wait)
            return
            ;;
        --ssh-config|-o|--output)
            mapfile -t COMPREPLY < <(compgen -f -- "$current")
            compopt -o filenames 2>/dev/null || true
            return
            ;;
        --type)
            _complete_values On ForceOff GracefulShutdown ForceRestart Nmi PowerCycle ForcePowerCycle
            return
            ;;
        --wait-ssh)
            _ssh_usg_complete "$HOME/.ssh/config"
            return
            ;;
    esac
    for ((i = start; i < COMP_CWORD; i++)); do
        word=${COMP_WORDS[i]}
        case $word in
            -u|--user|-p|--password|--timeout|--ssh-config|-n|--count|--type|--wait-ssh|--ssh-bin|--wait-timeout|--wait-interval|--initial-delay|-o|--output|--wait)
                ((i++))
                continue
                ;;
            -*)
                continue
                ;;
        esac
        if ((host_seen == 0)); then
            host_seen=1
        elif [[ -z $subcmd ]]; then
            subcmd=$word
        fi
    done
    if [[ $current == -* ]]; then
        case $subcmd in
            sel) _complete_values -h --help -n --count ;;
            reset) _complete_values -h --help --type --yes --wait-ssh --ssh-bin --wait-timeout --wait-interval --initial-delay --no-npu-check ;;
            screenshot) _complete_values -h --help -o --output --wait ;;
            status) _complete_values -h --help ;;
            *) _complete_values -h --help -u --user -p --password --timeout --ssh-config ;;
        esac
    elif ((host_seen == 0)); then
        _ssh_usg_complete "$HOME/.ssh/config"
    elif [[ -z $subcmd ]]; then
        _complete_values status sel reset screenshot
    fi
}

_cli_complete() {
    local command=${COMP_WORDS[0]} directory
    case $command in
        */*) directory=${command%/*} ;;
        *) directory=$PWD ;;
    esac
    [[ $directory != . ]] || directory=$PWD
    case ${command##*/}:${directory##*/} in
        __main__.py:container-dev) _container_dev_complete ;;
        cli.py:createuser) _profile_cli_complete createuser ;;
        cli.py:npu-top|__main__.py:npu-top) _npu_top_complete ;;
        *) COMPREPLY=() ;;
    esac
}

_cli_python_complete() {
    local _cli_completion_command=${COMP_WORDS[1]:-} _cli_completion_start=2
    _cli_completion_command=${_cli_completion_command%/}
    local directory=${_cli_completion_command%/*}
    [[ $_cli_completion_command == */* && $directory != . ]] || directory=$PWD
    local container_dev_directory=$_cli_completion_command
    [[ ${_cli_completion_command##*/} != __main__.py ]] || container_dev_directory=$directory
    [[ $container_dev_directory != . ]] || container_dev_directory=$PWD
    if ((COMP_CWORD > 1)) && [[ ${container_dev_directory##*/} == container-dev || $container_dev_directory -ef "$_ssh_completion_dir/container-dev" ]]; then
        _container_dev_complete; return
    fi
    if ((COMP_CWORD > 1)) && { [[ ${_cli_completion_command##*/} == dev ]] || [[ $_cli_completion_command == */dev/__main__.py ]]; }; then
        _build_complete; return
    fi
    if ((COMP_CWORD > 1)) && { [[ ${_cli_completion_command##*/} == npu-top ]] || [[ $_cli_completion_command == */npu-top/__main__.py ]] ||
        [[ ${_cli_completion_command##*/} == __main__.py && ${directory##*/} == npu-top ]]; }; then
        _npu_top_complete; return
    fi
    if ((COMP_CWORD > 1)) && { [[ ${_cli_completion_command##*/} == bmc.py ]] && [[ ${directory##*/} == ssh ]]; }; then
        _bmc_complete; return
    fi
    if ((COMP_CWORD > 1)) && [[ ${_cli_completion_command##*/} == cli.py && ${directory##*/} == createuser ]]; then
        _profile_cli_complete createuser; return
    fi
    if [[ -n ${_cli_python_original_function:-} ]]; then
        "$_cli_python_original_function" "$@"
    elif ((${#_cli_python_original_args[@]})); then
        mapfile -t COMPREPLY < <(compgen "${_cli_python_original_args[@]}" -- "${COMP_WORDS[COMP_CWORD]}")
    else
        mapfile -t COMPREPLY < <(compgen -f -- "${COMP_WORDS[COMP_CWORD]}")
        compopt -o filenames 2>/dev/null || true
    fi
}

complete -F _cli_complete cli.py
complete -F _container_dev_complete ./ssh/container-dev/__main__.py ssh/container-dev/__main__.py "$_ssh_completion_dir/container-dev/__main__.py"
complete -p __main__.py >/dev/null 2>&1 || complete -o default -F _cli_complete __main__.py
complete -F _build_complete "${_ssh_completion_dir%/ssh}/code/dev/__main__.py"
complete -F _npu_top_complete ./ssh/npu-top/__main__.py ssh/npu-top/__main__.py "$_ssh_completion_dir/npu-top/__main__.py"
complete -F _bmc_complete ./ssh/bmc.py ssh/bmc.py ./bmc.py bmc.py "$_ssh_completion_dir/bmc.py"
complete -F _cli_complete ./createuser/cli.py createuser/cli.py "$_ssh_completion_dir/createuser/cli.py"
# 保留已加载的 Python 补全函数及其选项；其他脚本仍交给原补全处理。
_cli_python_spec=$(complete -p python3 2>/dev/null) || _cli_python_spec=
if [[ $_cli_python_spec != *' -F _cli_python_complete '* ]]; then
    _cli_python_original_function=
    _cli_python_original_args=()
    if [[ $_cli_python_spec =~ ' -F '([^[:space:]]+) ]]; then
        _cli_python_original_function=${BASH_REMATCH[1]}
        eval "${_cli_python_spec/ -F $_cli_python_original_function / -F _cli_python_complete }"
    elif [[ -z $_cli_python_spec ]]; then
        complete -o default -F _cli_python_complete python3
    else
        _cli_capture_python_spec() {
            _cli_python_original_args=("${@:1:$#-1}")
        }
        eval "${_cli_python_spec/#complete /_cli_capture_python_spec }"
        unset -f _cli_capture_python_spec
        complete -o default -F _cli_python_complete python3
    fi
fi
unset _cli_python_spec
