// Minimal parser for flat JSON config files (model.json, det.json, rec.json, *.tuning.json).
#pragma once

#include <string>
#include <utility>
#include <vector>

// Values: number, string, array of numbers, true/false, null; other values (nested arrays or
// objects, arrays that are not all numbers) are skipped as kOther, so a file may hold
// "//" comment keys and any other valid JSON under unknown keys.
struct Value {
  enum Kind { kNum, kStr, kNumArr, kBool, kNull, kOther } kind = kOther;
  double num = 0;
  bool b = false;
  std::string str;
  std::vector<double> arr;

  // Constructors for the built-in default tables (tuning.cpp, model_config.cpp).
  static Value Number(double d) { Value v; v.kind = kNum; v.num = d; return v; }
  static Value String(std::string s) { Value v; v.kind = kStr; v.str = std::move(s); return v; }
  static Value Bool(bool b) { Value v; v.kind = kBool; v.b = b; return v; }
  static Value Numbers(std::vector<double> a) { Value v; v.kind = kNumArr; v.arr = std::move(a); return v; }
  static Value Null() { Value v; v.kind = kNull; return v; }
};

using FlatJson = std::vector<std::pair<std::string, Value>>;

// Parses `text` (the content of the file `path`, used in messages) as one JSON object. Throws
// std::runtime_error ("malformed config <path>: <why> at byte N") on a syntax error or trailing data.
FlatJson ParseFlatJson(const std::string& text, const std::string& path);

enum class ReadResult { kOk, kMissing, kMalformed };
// Reads and parses the file. Never fatal: a missing file is kMissing, a file that cannot be parsed
// is kMalformed (`*error` gets the message naming the file and the byte position).
ReadResult ReadFlatJson(const std::string& path, FlatJson& kv, std::string* error);
