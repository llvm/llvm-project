import json
import sys


# Validate the generated report in addition to the link exit status.
with open(sys.argv[1]) as stream:
    report = json.load(stream)
whitelisted = set(sys.argv[2:])
expected = {"_ZTS3Foo": "Foo", "_ZTS3Bar": "Bar", "_ZN2ns3bazEi": "ns::baz(int)"}
assert report["odr_check_performed"] is True
assert report["symbols_checked"] == 3
assert report["whitelisted_violations"] == len(whitelisted)
violations = report["violations"]
assert len(violations) == 3
assert {v["mangled"] for v in violations} == set(expected)
for violation in violations:
    name = violation["mangled"]
    assert violation["symbol"] == expected[name]
    assert violation["hash_mode"] == "TypeLayout"
    assert violation["whitelisted"] is (name in whitelisted)
    hashes = violation["hashes"]
    assert {h["hash"] for h in hashes} == {"11", "22"}
    assert len(hashes) == 2
    for bucket in hashes:
        definitions = bucket["definitions"]
        assert len(definitions) == 1
        assert definitions[0]["location"].startswith("whitelist.cpp:")
        suffix = ".a.o" if bucket["hash"] == "11" else ".b.o"
        assert definitions[0]["file"].endswith(suffix)
