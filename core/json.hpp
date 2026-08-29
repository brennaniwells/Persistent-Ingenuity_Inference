#pragma once
// Minimal recursive-descent JSON parser. No external dependencies, no
// exceptions escaping the parse boundary uncaught -- every malformed input
// throws std::runtime_error with a position so IR loading failures are
// debuggable instead of segfaulting on bad graph.json input.
//
// Not a general-purpose JSON library: no comments, no trailing commas,
// no unicode escape decoding beyond \uXXXX passthrough. Sufficient for
// graph.json produced by scripts/tracer.py. Swap for a real library
// (nlohmann/json, simdjson) if the schema grows past this.

#include <string>
#include <vector>
#include <map>
#include <memory>
#include <stdexcept>
#include <cctype>
#include <sstream>

namespace lattice::json {

enum class Type { Null, Bool, Number, String, Array, Object };

class Value {
public:
    Type type = Type::Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;
    std::vector<Value> arr_val;
    std::map<std::string, Value> obj_val;

    bool is_object() const { return type == Type::Object; }
    bool is_array() const { return type == Type::Array; }
    bool is_string() const { return type == Type::String; }
    bool is_number() const { return type == Type::Number; }
    bool is_null() const { return type == Type::Null; }

    const Value& at(const std::string& key) const {
        auto it = obj_val.find(key);
        if (it == obj_val.end())
            throw std::runtime_error("json: missing key '" + key + "'");
        return it->second;
    }

    bool has(const std::string& key) const {
        return obj_val.find(key) != obj_val.end();
    }

    std::string as_string() const {
        if (type != Type::String)
            throw std::runtime_error("json: expected string");
        return str_val;
    }

    double as_number() const {
        if (type != Type::Number)
            throw std::runtime_error("json: expected number");
        return num_val;
    }

    int64_t as_int() const { return static_cast<int64_t>(as_number()); }
};

class Parser {
public:
    explicit Parser(const std::string& text) : s(text), pos(0) {}

    Value parse() {
        skip_ws();
        Value v = parse_value();
        skip_ws();
        if (pos != s.size())
            throw std::runtime_error(err("trailing data after JSON value"));
        return v;
    }

private:
    const std::string& s;
    size_t pos;

    std::string err(const std::string& msg) const {
        std::ostringstream oss;
        oss << "json parse error at byte " << pos << ": " << msg;
        return oss.str();
    }

    char peek() const {
        if (pos >= s.size()) throw std::runtime_error(err("unexpected end of input"));
        return s[pos];
    }

    void skip_ws() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) pos++;
    }

    void expect(char c) {
        if (peek() != c) throw std::runtime_error(err(std::string("expected '") + c + "'"));
        pos++;
    }

    Value parse_value() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return parse_string_value();
        if (c == 't' || c == 'f') return parse_bool();
        if (c == 'n') return parse_null();
        return parse_number();
    }

    Value parse_object() {
        Value v; v.type = Type::Object;
        expect('{');
        skip_ws();
        if (peek() == '}') { pos++; return v; }
        while (true) {
            skip_ws();
            std::string key = parse_raw_string();
            skip_ws();
            expect(':');
            Value val = parse_value();
            v.obj_val[key] = std::move(val);
            skip_ws();
            if (peek() == ',') { pos++; continue; }
            expect('}');
            break;
        }
        return v;
    }

    Value parse_array() {
        Value v; v.type = Type::Array;
        expect('[');
        skip_ws();
        if (peek() == ']') { pos++; return v; }
        while (true) {
            v.arr_val.push_back(parse_value());
            skip_ws();
            if (peek() == ',') { pos++; continue; }
            expect(']');
            break;
        }
        return v;
    }

    std::string parse_raw_string() {
        expect('"');
        std::string out;
        while (true) {
            if (pos >= s.size()) throw std::runtime_error(err("unterminated string"));
            char c = s[pos++];
            if (c == '"') break;
            if (c == '\\' && pos < s.size()) {
                char esc = s[pos++];
                switch (esc) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    default: out += esc; break; // \uXXXX passthrough, not decoded
                }
            } else {
                out += c;
            }
        }
        return out;
    }

    Value parse_string_value() {
        Value v; v.type = Type::String;
        v.str_val = parse_raw_string();
        return v;
    }

    Value parse_bool() {
        Value v; v.type = Type::Bool;
        if (s.compare(pos, 4, "true") == 0) { v.bool_val = true; pos += 4; }
        else if (s.compare(pos, 5, "false") == 0) { v.bool_val = false; pos += 5; }
        else throw std::runtime_error(err("invalid literal"));
        return v;
    }

    Value parse_null() {
        if (s.compare(pos, 4, "null") != 0) throw std::runtime_error(err("invalid literal"));
        pos += 4;
        return Value{};
    }

    Value parse_number() {
        size_t start = pos;
        if (peek() == '-') pos++;
        while (pos < s.size() && (std::isdigit((unsigned char)s[pos]) || s[pos] == '.' ||
               s[pos] == 'e' || s[pos] == 'E' || s[pos] == '+' || s[pos] == '-')) pos++;
        if (pos == start) throw std::runtime_error(err("invalid number"));
        Value v; v.type = Type::Number;
        v.num_val = std::stod(s.substr(start, pos - start));
        return v;
    }
};

inline Value parse(const std::string& text) {
    Parser p(text);
    return p.parse();
}

} // namespace lattice::json
