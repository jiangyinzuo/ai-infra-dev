// 每字或标点为一个教学 token，段落内换行只用于排版。
const jiuLines = [
  "君不见，黄河之水天上来，奔流到海不复回。",
  "君不见，高堂明镜悲白发，朝如青丝暮成雪。",
  "人生得意须尽欢，莫使金樽空对月。",
  "天生我材必有用，千金散尽还复来。",
  "烹羊宰牛且为乐，会须一饮三百杯。",
  "岑夫子，丹丘生，将进酒，杯莫停。",
  "与君歌一曲，请君为我倾耳听。",
  "钟鼓馔玉不足贵，但愿长醉不愿醒。",
  "古来圣贤皆寂寞，惟有饮者留其名。",
  "陈王昔时宴平乐，斗酒十千恣欢谑。",
  "主人何为言少钱，径须沽取对君酌。",
  "五花马，千金裘，呼儿将出换美酒，",
  "与尔同销万古愁。"
]
const taoLines = [
  '晋太元中，武陵人捕鱼为业。缘溪行，',
  '忘路之远近。忽逢桃花林，夹岸数百步，',
  '中无杂树，芳草鲜美，落英缤纷。'
]

const corpusLines = { jiu:jiuLines, tao:taoLines }
export type Corpus = keyof typeof corpusLines
export function corpusTokens(name: Corpus) { return [...corpusLines[name].join('')] }
export function corpusVerses(name: Corpus): [number,number][] {
  let position=0
  return corpusLines[name].map(line => {
    const start=position
    position += [...line].length
    return [start,position]
  })
}
export const poemLength = corpusTokens('jiu').length
export const corpusLength = (name:Corpus) => corpusTokens(name).length

// ↵ 表示全文读完后的下一步。一次给全文分配 ID，截取前 N 个 token 不改变映射。
const distinctCharacters = new Set([...corpusTokens('jiu'),...corpusTokens('tao'),'↵'])
export const minVocabSize = distinctCharacters.size
export const defaultVocabSize = 129280 // DeepSeek-V3 config.json 的 vocab_size

// 固定种子的均匀无放回抽样。只保存诗中用到的词条，空间与模型词表大小无关。
export function sampleTokens(size: number, corpus:Corpus = 'jiu') {
  if (!Number.isInteger(size) || size < minVocabSize || size > 2**31-1) throw new RangeError('词表大小无效')
  const ids = new Map<string,number>()
  const chars = new Map<number,string>()
  let seed = 20261215
  // 固定种子下，两段文本默认前 16 个 token 都覆盖 TP 2 × PCP 2 的词表分片。
  // 将 32 位输出等宽分桶，丢弃不能整除的尾部和已经占用的 ID。
  const width = Math.floor(2**32 / size)
  for (const ch of distinctCharacters) {
    let id: number
    do {
      seed = (Math.imul(1664525,seed) + 1013904223) >>> 0
      id = Math.floor(seed / width)
    } while (id >= size || chars.has(id))
    ids.set(ch,id)
    chars.set(id,ch)
  }
  const tokens=[...corpusTokens(corpus),'↵']
  return { size, corpus, characters:tokens, ids:tokens.map(ch => ids.get(ch)!), character:(id:number) => chars.get(id) ?? '□', edited:false }
}

export type TokenInput = ReturnType<typeof sampleTokens>
