// 每字或标点为一个教学 token，段落内换行只用于排版。
const yueLines = [
  '庆历四年春，滕子京谪守巴陵郡。越明年，政通人和，百废具兴，乃重修岳阳楼，增其旧制，刻唐贤今人诗赋于其上，属予作文以记之。',
  '予观夫巴陵胜状，在洞庭一湖。衔远山，吞长江，浩浩汤汤，横无际涯，朝晖夕阴，气象万千，此则岳阳楼之大观也，前人之述备矣。',
  '然则北通巫峡，南极潇湘，迁客骚人，多会于此，览物之情，得无异乎？',
  '若夫淫雨霏霏，连月不开，阴风怒号，浊浪排空，日星隐曜，山岳潜形，商旅不行，樯倾楫摧，薄暮冥冥，虎啸猿啼。',
  '登斯楼也，则有去国怀乡，忧谗畏讥，满目萧然，感极而悲者矣。',
  '至若春和景明，波澜不惊，上下天光，一碧万顷，沙鸥翔集，锦鳞游泳，岸芷汀兰，郁郁青青。',
  '而或长烟一空，皓月千里，浮光跃金，静影沉璧，渔歌互答，此乐何极！',
  '登斯楼也，则有心旷神怡，宠辱偕忘，把酒临风，其喜洋洋者矣。',
  '嗟夫！予尝求古仁人之心，或异二者之为，何哉？',
  '不以物喜，不以己悲，居庙堂之高则忧其民，处江湖之远则忧其君。',
  '是进亦忧，退亦忧。然则何时而乐耶？其必曰“先天下之忧而忧，后天下之乐而乐”乎！',
  '噫！微斯人，吾谁与归？时六年九月十五日。',
]
const taoLines = [
  '晋太元中，武陵人捕鱼为业。缘溪行，忘路之远近。忽逢桃花林，夹岸数百步，中无杂树，芳草鲜美，落英缤纷。渔人甚异之，复前行，欲穷其林。',
  '林尽水源，便得一山，山有小口，仿佛若有光。便舍船，从口入。初极狭，才通人。复行数十步，豁然开朗。',
  '土地平旷，屋舍俨然，有良田、美池、桑竹之属。阡陌交通，鸡犬相闻。其中往来种作，男女衣着，悉如外人。黄发垂髫，并怡然自乐。',
  '见渔人，乃大惊，问所从来。具答之。便要还家，设酒杀鸡作食。村中闻有此人，咸来问讯。',
  '自云先世避秦时乱，率妻子邑人来此绝境，不复出焉，遂与外人间隔。问今是何世，乃不知有汉，无论魏晋。此人一一为具言所闻，皆叹惋。',
  '余人各复延至其家，皆出酒食。停数日，辞去。此中人语云：“不足为外人道也。”',
  '既出，得其船，便扶向路，处处志之。及郡下，诣太守，说如此。太守即遣人随其往，寻向所志，遂迷，不复得路。',
  '南阳刘子骥，高尚士也，闻之，欣然规往。未果，寻病终。后遂无问津者。',
]

const corpusLines = { yue:yueLines, tao:taoLines }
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
export const poemLength = corpusTokens('yue').length
export const corpusLength = (name:Corpus) => corpusTokens(name).length
export const maxCorpusLength = Math.max(...(Object.keys(corpusLines) as Corpus[]).map(corpusLength))

// ↵ 表示全文读完后的下一步。一次给全文分配 ID，截取前 N 个 token 不改变映射。
const distinctCharacters = new Set([...corpusTokens('yue'),...corpusTokens('tao'),'↵'])
export const minVocabSize = distinctCharacters.size
export const defaultVocabSize = 129280 // DeepSeek-V3 config.json 的 vocab_size

// 固定种子的均匀无放回抽样。只保存文本中用到的词条，空间与模型词表大小无关。
export function sampleTokens(size: number, corpus:Corpus = 'yue') {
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
