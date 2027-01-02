import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { VLLM_NONE_HASH, hashBlockTokensSha256, sha256Hex } from './sha256.ts'

describe('FIPS 180-4 SHA-256 & vLLM chained prefix hashing', () => {
  it('matches official NIST SHA-256 test vectors exactly', () => {
    assert.equal(sha256Hex(''), 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855')
    assert.equal(sha256Hex('abc'), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')
    assert.equal(
      sha256Hex('abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq'),
      '248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1',
    )
  })

  it('produces parent-chained 64-hex digests that diverge on any parent change', () => {
    assert.match(VLLM_NONE_HASH, /^[0-9a-f]{64}$/)
    const h0 = hashBlockTokensSha256(null, 'block0:tok[0..127]')
    const h1A = hashBlockTokensSha256(h0, 'block1:tok[128..255]')
    const h1B = hashBlockTokensSha256(h0, 'block1:tok[128..255]')
    const h1DiffParent = hashBlockTokensSha256(VLLM_NONE_HASH, 'block1:tok[128..255]')

    assert.equal(h1A, h1B)
    assert.notEqual(h1A, h1DiffParent)
    assert.match(h1A, /^[0-9a-f]{64}$/)
  })
})
