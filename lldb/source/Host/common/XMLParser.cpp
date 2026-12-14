//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Host/XMLParser.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/ConvertUTF.h"

using namespace lldb_private;
using namespace lldb_private::xml;

namespace {

class Parser {
public:
  explicit Parser(Handler &handler) : m_handler(handler) {}
  llvm::Error Parse(llvm::StringRef input);

private:
  llvm::Error Decode(llvm::StringRef input);
  llvm::Error ParseMisc();
  llvm::Error ParseElement();
  llvm::Error ParseStartTag();
  llvm::Error ParseAttValue(std::string &value);
  llvm::Error ParseReference(std::string &out);
  llvm::Error ParseComment();
  llvm::Error ParsePI();
  llvm::Error ParseName(llvm::StringRef &name);
  /// Character data is accumulated and reported in a single Characters call
  /// before the next start or end tag. When the data is a single contiguous
  /// slice of the input, no copy is made.
  void AppendText(llvm::StringRef text);
  std::string &TextBuffer();
  void FlushText();

  llvm::Error MakeError(const llvm::Twine &message) const;
  llvm::Error Expect(llvm::StringRef str);
  bool Consume(llvm::StringRef str);
  bool SkipSpace();
  bool AtEnd() const { return m_pos >= m_text.size(); }
  llvm::StringRef Rest() const { return m_text.drop_front(m_pos); }
  uint32_t PeekCodePoint(unsigned &length) const;

  Handler &m_handler;
  /// The document, either the input itself or m_storage if line endings had
  /// to be normalized.
  llvm::StringRef m_text;
  std::string m_storage;
  size_t m_pos = 0;
  std::vector<llvm::StringRef> m_open;

  llvm::StringRef m_pending_text;
  std::string m_text_buffer;
};

} // namespace

Handler::~Handler() = default;

static bool IsSpace(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

/// XML 1.0 [2] Char.
static bool IsChar(uint32_t c) {
  return c == 0x9 || c == 0xA || c == 0xD || // Tab, LF and CR
         (c >= 0x20 && c <= 0xD7FF) ||       // BMP up to the surrogates
         (c >= 0xE000 && c <= 0xFFFD) ||     // BMP after the surrogates, except
                                             // the noncharacters U+FFFE-U+FFFF
         (c >= 0x10000 && c <= 0x10FFFF);    // Supplementary planes
}

/// XML 1.0 [4] NameStartChar.
static bool IsNameStartChar(uint32_t c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == ':' ||
         c == '_' ||                     // ASCII letters, ':' and '_'
         (c >= 0xC0 && c <= 0xD6) ||     // Latin-1 letters before U+00D7
                                         // (multiplication sign)
         (c >= 0xD8 && c <= 0xF6) ||     // Latin-1 letters before U+00F7
                                         // (division sign)
         (c >= 0xF8 && c <= 0x2FF) ||    // Latin-1 letters, Latin Extended,
                                         // IPA and spacing modifier letters
         (c >= 0x370 && c <= 0x37D) ||   // Greek, before U+037E (Greek
                                         // question mark)
         (c >= 0x37F && c <= 0x1FFF) ||  // Greek through Greek Extended
         (c >= 0x200C && c <= 0x200D) || // Zero width non-joiner and joiner
         (c >= 0x2070 && c <= 0x218F) || // Superscripts and subscripts
                                         // through number forms
         (c >= 0x2C00 && c <= 0x2FEF) || // Glagolitic through CJK and Kangxi
                                         // radicals
         (c >= 0x3001 && c <= 0xD7FF) || // CJK, kana and Hangul, up to the
                                         // surrogates
         (c >= 0xF900 && c <= 0xFDCF) || // CJK compatibility ideographs and
                                         // Arabic presentation forms, before
                                         // the noncharacters U+FDD0-U+FDEF
         (c >= 0xFDF0 && c <= 0xFFFD) || // Arabic presentation forms through
                                         // specials, except U+FFFE-U+FFFF
         (c >= 0x10000 && c <= 0xEFFFF); // Supplementary planes 1-14,
                                         // excluding the private use planes
}

/// XML 1.0 [4a] NameChar.
static bool IsNameChar(uint32_t c) {
  return IsNameStartChar(c) || c == '-' || c == '.' ||
         (c >= '0' && c <= '9') ||     // ASCII digits, '-' and '.'
         c == 0xB7 ||                  // Middle dot
         (c >= 0x300 && c <= 0x36F) || // Combining diacritical marks
         (c >= 0x203F && c <= 0x2040); // Undertie and character tie
}

static void AppendUTF8(uint32_t c, std::string &out) {
  char buffer[UNI_MAX_UTF8_BYTES_PER_CODE_POINT];
  char *end = buffer;
  llvm::ConvertCodePointToUTF8(c, end);
  out.append(buffer, end);
}

llvm::Error Parser::MakeError(const llvm::Twine &message) const {
  // Decode can fail before line endings are normalized, so count "\r\n",
  // "\r" and "\n" as line breaks.
  llvm::StringRef prefix = m_text.take_front(m_pos);
  size_t line =
      prefix.count('\n') + prefix.count('\r') - prefix.count("\r\n") + 1;
  return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                 "line " + llvm::Twine(line) + ": " + message);
}

bool Parser::Consume(llvm::StringRef str) {
  if (!Rest().starts_with(str))
    return false;
  m_pos += str.size();
  return true;
}

llvm::Error Parser::Expect(llvm::StringRef str) {
  if (Consume(str))
    return llvm::Error::success();
  return MakeError("expected '" + str + "'");
}

bool Parser::SkipSpace() {
  size_t start = m_pos;
  while (!AtEnd() && IsSpace(m_text[m_pos]))
    ++m_pos;
  return m_pos != start;
}

uint32_t Parser::PeekCodePoint(unsigned &length) const {
  const auto *start =
      reinterpret_cast<const llvm::UTF8 *>(m_text.data() + m_pos);
  const llvm::UTF8 *source = start;
  llvm::UTF32 c = 0;
  if (AtEnd() ||
      llvm::convertUTF8Sequence(&source, start + (m_text.size() - m_pos), &c,
                                llvm::strictConversion) != llvm::conversionOK)
    c = 0;
  length = source - start;
  return c;
}

llvm::Error Parser::Decode(llvm::StringRef input) {
  // Skip the UTF-8 byte order mark.
  input.consume_front("\xEF\xBB\xBF");
  m_text = input;

  // Validate the input in place and only copy it if line endings need to be
  // normalized.
  bool has_cr = false;
  const auto *begin = reinterpret_cast<const llvm::UTF8 *>(input.data());
  const auto *source = begin;
  const auto *end = begin + input.size();
  while (source != end) {
    m_pos = source - begin;
    llvm::UTF32 c;
    if (llvm::convertUTF8Sequence(&source, end, &c, llvm::strictConversion) !=
        llvm::conversionOK)
      return MakeError("invalid UTF-8 input");
    if (!IsChar(c))
      return MakeError("invalid character U+" + llvm::utohexstr(c));
    has_cr |= c == '\r';
  }
  m_pos = 0;

  // Normalize line endings (XML 1.0 section 2.11): translate each "\r\n" pair
  // and each "\r" that isn't followed by "\n" into a single "\n". Other
  // sequences of line breaks are preserved, e.g. "\r\r" becomes "\n\n".
  if (has_cr) {
    m_storage.reserve(input.size());
    llvm::StringRef rest = input;
    while (true) {
      size_t cr = rest.find('\r');
      m_storage.append(rest.take_front(cr));
      if (cr == llvm::StringRef::npos)
        break;
      m_storage.push_back('\n');
      rest = rest.drop_front(cr + 1);
      rest.consume_front("\n");
    }
    m_text = m_storage;
  }
  return llvm::Error::success();
}

llvm::Error Parser::ParseName(llvm::StringRef &name) {
  size_t start = m_pos;
  unsigned length;
  if (!IsNameStartChar(PeekCodePoint(length)))
    return MakeError("expected a name");
  m_pos += length;
  while (IsNameChar(PeekCodePoint(length)))
    m_pos += length;
  name = m_text.slice(start, m_pos);
  return llvm::Error::success();
}

llvm::Error Parser::ParseComment() {
  size_t end = m_text.find("--", m_pos);
  if (end == llvm::StringRef::npos)
    return MakeError("unterminated comment");
  m_pos = end + 2;
  return Expect(">");
}

llvm::Error Parser::ParsePI() {
  llvm::StringRef target;
  if (llvm::Error error = ParseName(target))
    return error;
  if (target.equals_insensitive("xml"))
    return MakeError("reserved processing instruction target");
  if (Consume("?>"))
    return llvm::Error::success();
  if (!SkipSpace())
    return MakeError("expected whitespace after the processing instruction "
                     "target");
  size_t end = m_text.find("?>", m_pos);
  if (end == llvm::StringRef::npos)
    return MakeError("unterminated processing instruction");
  m_pos = end + 2;
  return llvm::Error::success();
}

llvm::Error Parser::ParseMisc() {
  while (true) {
    if (SkipSpace())
      continue;
    if (Consume("<!--")) {
      if (llvm::Error error = ParseComment())
        return error;
    } else if (Consume("<?")) {
      if (llvm::Error error = ParsePI())
        return error;
    } else {
      return llvm::Error::success();
    }
  }
}

llvm::Error Parser::ParseReference(std::string &out) {
  if (Consume("#")) {
    unsigned radix = Consume("x") ? 16 : 10;
    size_t end = m_text.find(';', m_pos);
    llvm::StringRef digits = m_text.slice(m_pos, end);
    uint32_t c = 0;
    if (end == llvm::StringRef::npos || digits.getAsInteger(radix, c) ||
        !IsChar(c))
      return MakeError("invalid character reference");
    AppendUTF8(c, out);
    m_pos = end + 1;
    return llvm::Error::success();
  }

  llvm::StringRef name;
  if (llvm::Error error = ParseName(name))
    return error;
  if (llvm::Error error = Expect(";"))
    return error;
  const char *replacement = llvm::StringSwitch<const char *>(name)
                                .Case("lt", "<")
                                .Case("gt", ">")
                                .Case("amp", "&")
                                .Case("apos", "'")
                                .Case("quot", "\"")
                                .Default(nullptr);
  if (!replacement)
    return MakeError("undeclared entity '" + name + "'");
  out += replacement;
  return llvm::Error::success();
}

void Parser::AppendText(llvm::StringRef text) {
  if (text.empty())
    return;
  if (m_text_buffer.empty() && m_pending_text.empty()) {
    m_pending_text = text;
    return;
  }
  TextBuffer().append(text);
}

std::string &Parser::TextBuffer() {
  if (m_text_buffer.empty())
    m_text_buffer.assign(m_pending_text.data(), m_pending_text.size());
  return m_text_buffer;
}

void Parser::FlushText() {
  llvm::StringRef text =
      m_text_buffer.empty() ? m_pending_text : llvm::StringRef(m_text_buffer);
  if (!text.empty())
    m_handler.Characters(text);
  m_pending_text = {};
  m_text_buffer.clear();
}

llvm::Error Parser::ParseAttValue(std::string &value) {
  if (AtEnd() || (m_text[m_pos] != '"' && m_text[m_pos] != '\''))
    return MakeError("expected a quoted attribute value");
  char quote = m_text[m_pos++];
  while (true) {
    if (AtEnd())
      return MakeError("unterminated attribute value");
    char c = m_text[m_pos];
    if (c == quote) {
      ++m_pos;
      return llvm::Error::success();
    }
    if (c == '<')
      return MakeError("'<' in attribute value");
    if (c == '&') {
      ++m_pos;
      if (llvm::Error error = ParseReference(value))
        return error;
      continue;
    }
    value.push_back(IsSpace(c) ? ' ' : c);
    ++m_pos;
  }
}

llvm::Error Parser::ParseStartTag() {
  llvm::StringRef element;
  if (llvm::Error error = ParseName(element))
    return error;
  std::vector<std::pair<llvm::StringRef, std::string>> attributes;
  llvm::StringSet<> names;
  bool is_empty;

  while (true) {
    bool space = SkipSpace();
    if (Consume("/>")) {
      is_empty = true;
      break;
    }
    if (Consume(">")) {
      is_empty = false;
      break;
    }
    if (!space)
      return MakeError("expected whitespace, '>' or '/>'");
    llvm::StringRef name;
    if (llvm::Error error = ParseName(name))
      return error;
    if (!names.insert(name).second)
      return MakeError("duplicate attribute '" + name + "'");
    SkipSpace();
    if (llvm::Error error = Expect("="))
      return error;
    SkipSpace();
    std::string value;
    if (llvm::Error error = ParseAttValue(value))
      return error;
    attributes.emplace_back(name, std::move(value));
  }

  std::vector<Attribute> refs;
  for (const auto &[attr_name, value] : attributes)
    refs.push_back({attr_name, value});
  FlushText();
  m_handler.StartElement(element, refs);
  if (is_empty)
    m_handler.EndElement(element);
  else
    m_open.push_back(element);
  return llvm::Error::success();
}

llvm::Error Parser::ParseElement() {
  if (!Consume("<"))
    return MakeError("expected the root element");
  if (llvm::Error error = ParseStartTag())
    return error;

  while (!m_open.empty()) {
    if (AtEnd())
      return MakeError("missing end tag for element '" + m_open.back() + "'");
    if (Consume("</")) {
      llvm::StringRef name;
      if (llvm::Error error = ParseName(name))
        return error;
      if (name != m_open.back())
        return MakeError("end tag '" + name + "' does not match '" +
                         m_open.back() + "'");
      SkipSpace();
      if (llvm::Error error = Expect(">"))
        return error;
      FlushText();
      m_handler.EndElement(name);
      m_open.pop_back();
    } else if (Consume("<!--")) {
      if (llvm::Error error = ParseComment())
        return error;
    } else if (Consume("<![CDATA[")) {
      size_t end = m_text.find("]]>", m_pos);
      if (end == llvm::StringRef::npos)
        return MakeError("unterminated CDATA section");
      AppendText(m_text.slice(m_pos, end));
      m_pos = end + 3;
    } else if (Consume("<?")) {
      if (llvm::Error error = ParsePI())
        return error;
    } else if (Consume("<")) {
      if (llvm::Error error = ParseStartTag())
        return error;
    } else if (Consume("&")) {
      if (llvm::Error error = ParseReference(TextBuffer()))
        return error;
    } else {
      size_t end = std::min(m_text.find_first_of("<&", m_pos), m_text.size());
      llvm::StringRef text = m_text.slice(m_pos, end);
      if (text.contains("]]>"))
        return MakeError("']]>' in character data");
      AppendText(text);
      m_pos = end;
    }
  }
  return llvm::Error::success();
}

llvm::Error Parser::Parse(llvm::StringRef input) {
  if (llvm::Error error = Decode(input))
    return error;

  if (llvm::Error error = ParseMisc())
    return error;
  if (llvm::Error error = ParseElement())
    return error;
  if (llvm::Error error = ParseMisc())
    return error;
  if (!AtEnd())
    return MakeError("extra content at the end of the document");
  return llvm::Error::success();
}

llvm::Error xml::Parse(llvm::StringRef input, Handler &handler) {
  return Parser(handler).Parse(input);
}
