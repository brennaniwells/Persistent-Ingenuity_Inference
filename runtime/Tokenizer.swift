import Foundation

/// Minimal Hugging Face `tokenizer.json` implementation for BPE/WordPiece
/// vocabularies. It is intentionally explicit about unsupported tokenizers:
/// the runtime must fail rather than silently produce incorrect token IDs.
final class HFTokenizer {
    enum Kind: String {
        case bpe = "BPE"
        case wordPiece = "WordPiece"
    }

    let kind: Kind
    let vocabulary: [String: Int]
    let idToToken: [Int: String]
    let merges: [String: Int]
    let unknownToken: String?
    let unkId: Int?
    let specialTokens: [String: Int]

    private init(kind: Kind, vocabulary: [String: Int], merges: [String: Int],
                 unknownToken: String?, specialTokens: [String: Int]) {
        self.kind = kind
        self.vocabulary = vocabulary
        self.idToToken = vocabulary.reduce(into: [:]) { $0[$1.value] = $1.key }
        self.merges = merges
        self.unknownToken = unknownToken
        self.unkId = unknownToken.flatMap { vocabulary[$0] }
        self.specialTokens = specialTokens
    }

    static func load(from url: URL) throws -> HFTokenizer {
        let data = try Data(contentsOf: url, options: [.mappedIfSafe])
        let object = try JSONSerialization.jsonObject(with: data)
        guard let root = object as? [String: Any],
              let model = root["model"] as? [String: Any],
              let modelType = model["type"] as? String,
              let kind = Kind(rawValue: modelType) else {
            throw TokenizerError.unsupported("tokenizer.json does not contain a supported BPE/WordPiece model")
        }

        guard let rawVocab = model["vocab"] as? [String: Any] else {
            throw TokenizerError.invalid("model.vocab is missing")
        }
        var vocab: [String: Int] = [:]
        vocab.reserveCapacity(rawVocab.count)
        for (token, rawID) in rawVocab {
            guard let id = (rawID as? NSNumber)?.intValue, id >= 0 else {
                throw TokenizerError.invalid("invalid vocabulary id for \(token)")
            }
            vocab[token] = id
        }

        var mergeMap: [String: Int] = [:]
        if let rawMerges = model["merges"] as? [Any] {
            for (rank, value) in rawMerges.enumerated() {
                guard let merge = value as? String else {
                    throw TokenizerError.invalid("invalid merge entry at rank \(rank)")
                }
                mergeMap[merge] = rank
            }
        }

        var special: [String: Int] = [:]
        if let added = root["added_tokens"] as? [[String: Any]] {
            for item in added {
                guard let content = item["content"] as? String,
                      let id = (item["id"] as? NSNumber)?.intValue else { continue }
                special[content] = id
            }
        }

        let unknown = model["unk_token"] as? String
        return HFTokenizer(kind: kind, vocabulary: vocab, merges: mergeMap,
                           unknownToken: unknown, specialTokens: special)
    }

    func encode(_ text: String) throws -> [Int] {
        guard !text.isEmpty else { return [] }
        let pieces = pretokenize(text)
        var result: [Int] = []
        for piece in pieces {
            if let specialID = specialTokens[piece] {
                result.append(specialID)
                continue
            }
            switch kind {
            case .bpe:
                result.append(contentsOf: try encodeBPE(piece))
            case .wordPiece:
                result.append(contentsOf: try encodeWordPiece(piece))
            }
        }
        return result
    }

    func decode(_ ids: [Int]) -> String {
        ids.compactMap { idToToken[$0] }.joined()
    }

    private func encodeBPE(_ text: String) throws -> [Int] {
        let chars = Array(text).map(String.init)
        guard !chars.isEmpty else { return [] }
        if chars.count == 1, let id = vocabulary[chars[0]] { return [id] }

        var symbols = chars
        while symbols.count > 1 {
            var bestIndex: Int?
            var bestRank = Int.max
            for i in 0..<(symbols.count - 1) {
                let key = symbols[i] + " " + symbols[i + 1]
                if let rank = merges[key], rank < bestRank {
                    bestRank = rank
                    bestIndex = i
                }
            }
            guard let index = bestIndex else { break }
            symbols[index] += symbols[index + 1]
            symbols.remove(at: index + 1)
        }

        var ids: [Int] = []
        for symbol in symbols {
            if let id = vocabulary[symbol] {
                ids.append(id)
            } else if let unkId {
                ids.append(unkId)
            } else {
                throw TokenizerError.unknownToken(symbol)
            }
        }
        return ids
    }

    private func encodeWordPiece(_ text: String) throws -> [Int] {
        let chars = Array(text)
        var ids: [Int] = []
        var start = 0
        while start < chars.count {
            var end = chars.count
            var found: String?
            while end > start {
                var candidate = String(chars[start..<end])
                if start > 0 { candidate = "##" + candidate }
                if vocabulary[candidate] != nil {
                    found = candidate
                    break
                }
                end -= 1
            }
            guard let token = found, let id = vocabulary[token] else {
                guard let unkId else { throw TokenizerError.unknownToken(String(chars[start])) }
                ids.append(unkId)
                start += 1
                continue
            }
            ids.append(id)
            start = end
        }
        return ids
    }

    private func pretokenize(_ text: String) -> [String] {
        // Respect whitespace boundaries while preserving common BPE spacing
        // semantics. Full Hugging Face pre-tokenizer graphs are intentionally
        // not guessed here; models that require a regex/byte-level pretokenizer
        // should supply tokenizer.json with a compatible wrapper upstream.
        text.split(whereSeparator: { $0.isWhitespace }).map(String.init)
    }
}

enum TokenizerError: Error, CustomStringConvertible {
    case invalid(String)
    case unsupported(String)
    case unknownToken(String)

    var description: String {
        switch self {
        case .invalid(let reason): return "Tokenizer is invalid: \(reason)"
        case .unsupported(let reason): return "Tokenizer is unsupported: \(reason)"
        case .unknownToken(let token): return "Tokenizer cannot encode token fragment: \(token)"
        }
    }
}
