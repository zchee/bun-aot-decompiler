use super::*;

fn build_two_group_table() -> Vec<u8> {
    // Reserve 42 * 4 = 168 bytes for places.
    let mut bytes = vec![0u8; PREFIX_CODES_HEADER_SIZE];
    let mut places = [0u32; NUMBER_OF_CODE_PLACES];

    // Table layout helper: build a simple 2-bit short table for code_idx, and a long-word table
    // for code 40 (prefix_length).
    // Let's make tables 0..40 identical trivial 2-bit tables covering symbols:
    // 00 -> (len=2, sym=0x00), 01 -> (len=2, sym=b'a'), 10 -> (len=2, sym=b'b'), 11 -> (len=2, sym=b'c')
    // Except let's also add a long-code branch on table 0 (after 'a'):
    // shortCodeBits = 1 (shift = 63):
    //   idx 0 ('0') -> short(len=1, sym=b'a')
    //   idx 1 ('1') -> long (len=0):
    //     2-bit codes: 10 (sym=0x00), 110 (3-bit sym=b'b'), 111 (3-bit sym=b'c')
    // Canonical Huffman for LongWords on table 0:
    //   shortCodeBits = 1, first_word = 0b10 = 2.
    //   len=2: count=1 (word=2 -> '0x00') -> next first_word = (2 + 1) << 1 = 6 (0b110)
    //   len=3: count=2 (word=6 -> b'b', word=7 -> b'c')
    let t0_off = bytes.len();
    places[0] = ((t0_off as u32) << 6) | 63;
    // 1 << 1 = 2 u16 entries:
    bytes.extend_from_slice(&((1u16 << 8) | u16::from(b'a')).to_le_bytes());
    bytes.extend_from_slice(&0u16.to_le_bytes()); // triggers find_long_word
    // LongWords: first_word=2, short_words=1 (one short symbol `b'a'` precedes long symbols)
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    let mut nums = [0u8; MAX_PREFIX_CODE_BITS];
    nums[1] = 1; // length 2 has 1 word
    nums[2] = 2; // length 3 has 2 words
    bytes.extend_from_slice(&nums);
    bytes.extend_from_slice(&[b'a', 0u8, b'b', b'c']);

    // Shared 2-bit table for 1..40: shortCodeBits = 2 (shift = 62):
    // 00 -> len=2, 0
    // 01 -> len=2, b'a'
    // 10 -> len=2, b'b'
    // 11 -> len=2, b'c'
    let shared_off = bytes.len();
    for slot in &mut places[1..NUMBER_OF_TEXT_CODES] {
        *slot = ((shared_off as u32) << 6) | 62;
    }
    bytes.extend_from_slice(&(2u16 << 8).to_le_bytes());
    bytes.extend_from_slice(&((2u16 << 8) | u16::from(b'a')).to_le_bytes());
    bytes.extend_from_slice(&((2u16 << 8) | u16::from(b'b')).to_le_bytes());
    bytes.extend_from_slice(&((2u16 << 8) | u16::from(b'c')).to_le_bytes());

    // Table 40 (prefix length): 2-bit: 00->0, 01->1, 10->2, 11->3
    let plen_off = bytes.len();
    places[PREFIX_LENGTH_CODE] = ((plen_off as u32) << 6) | 62;
    bytes.extend_from_slice(&(2u16 << 8).to_le_bytes());
    bytes.extend_from_slice(&((2u16 << 8) | 1u16).to_le_bytes());
    bytes.extend_from_slice(&((2u16 << 8) | 2u16).to_le_bytes());
    bytes.extend_from_slice(&((2u16 << 8) | 3u16).to_le_bytes());

    let end_of_codes = bytes.len();
    places[NUMBER_OF_TEXT_CODES] = (end_of_codes as u32) << 6;

    for (i, p) in places.iter().enumerate() {
        bytes[i * 4..(i + 1) * 4].copy_from_slice(&p.to_le_bytes());
    }

    // Now encode 9 strings (group 0 = 8 strings, group 1 = 1 string).
    // Group 0:
    // s0 = "ab" -> prev=0 (punct, shared): 'a'(01) -> prev='a' (table 0): 'b'(110) -> prev='b' (table 1): 0(00)
    // s1 = "ac" -> prefix_len=1 (01), prev='a' (table 0): 'c'(111) -> prev='c' (table 2): 0(00)
    // s2 = "a"  -> prefix_len=1 (01), prev='a' (table 0): 0(10)
    // s3 = ""   -> prefix_len=0 (00), prev=0 (shared): 0(00)
    // s4..s7 = "a", "ab", "ac", "aa"
    let g0_bits = encode_bits(&[
        (0b01, 2),
        (0b110, 3),
        (0b00, 2), // "ab"
        (0b01, 2),
        (0b111, 3),
        (0b00, 2), // "ac"
        (0b01, 2),
        (0b10, 2), // "a"
        (0b00, 2),
        (0b00, 2), // ""
        (0b00, 2),
        (0b01, 2),
        (0b10, 2), // "a"
        (0b01, 2),
        (0b110, 3),
        (0b00, 2), // "ab"
        (0b01, 2),
        (0b111, 3),
        (0b00, 2), // "ac"
        (0b01, 2),
        (0b0, 1),
        (0b10, 2), // "aa"
    ]);
    // Group 1:
    // s8 = "ba" -> prev=0 (shared): 'b'(10) -> prev='b'(t1): 'a'(01) -> prev='a'(t0): 0(10)
    let g1_bits = encode_bits(&[(0b10, 2), (0b01, 2), (0b10, 2)]);

    // Group index: 2 * u32 = [0, g0_bits.len()]
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(&(g0_bits.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&g0_bits);
    bytes.extend_from_slice(&g1_bits);
    bytes
}

fn encode_bits(tokens: &[(u32, u8)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cur = 0u8;
    let mut used = 0u8;
    for &(val, len) in tokens {
        for shift in (0..len).rev() {
            let bit = ((val >> shift) & 1) as u8;
            cur = (cur << 1) | bit;
            used += 1;
            if used == 8 {
                out.push(cur);
                cur = 0;
                used = 0;
            }
        }
    }
    if used > 0 {
        out.push(cur << (8 - used));
    }
    out
}

#[test]
fn decodes_short_and_long_codes_across_groups() {
    let data = build_two_group_table();
    let coded = CodedTexts::parse(&data, 9).expect("valid synthetic coded texts");
    assert_eq!(coded.len(), 9);
    assert_eq!(coded.group_count(), 2);

    let expected = [
        b"ab".as_slice(),
        b"ac",
        b"a",
        b"",
        b"a",
        b"ab",
        b"ac",
        b"aa",
        b"ba",
    ];

    let all = coded
        .decode_all_parallel()
        .expect("parallel decode succeeds");
    let got: Vec<&[u8]> = all.iter().map(|d| d.bytes.as_slice()).collect();
    assert_eq!(got, expected);

    for (idx, exp) in expected.iter().enumerate() {
        let single = coded.decode_at(idx).expect("single decode succeeds");
        assert_eq!(single.as_slice(), *exp);
    }
}

#[test]
fn empty_coded_texts_returns_empty() {
    let coded = CodedTexts::parse(&[], 0).expect("empty is valid");
    assert!(coded.is_empty());
    assert_eq!(coded.group_count(), 0);
    assert!(
        coded
            .decode_all_parallel()
            .expect("empty parallel")
            .is_empty()
    );
}

#[test]
fn rejects_truncated_coded_texts() {
    let data = build_two_group_table();
    let truncated = &data[..100];
    assert!(CodedTexts::parse(truncated, 1).is_err());
    let coded = CodedTexts::parse(&data, 9).expect("valid");
    assert!(coded.decode_at(9).is_err());
}
