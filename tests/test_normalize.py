from voiceguard.normalize import digit_runs, luhn_ok, redact, verhoeff_check_digit, verhoeff_ok, words


def runs(text):
    return [r.digits for r in digit_runs(text)]


def test_luhn_known_values():
    assert luhn_ok("4532015112830366")
    assert not luhn_ok("4532015112830367")


def test_verhoeff_roundtrip():
    base = "23412341234"
    full = base + verhoeff_check_digit(base)
    assert verhoeff_ok(full)
    assert not verhoeff_ok(full[:-1] + str((int(full[-1]) + 1) % 10))


def test_spoken_digit_forms_join_into_one_run():
    assert runs("card 4532 0151 1283 0366 ok") == ["4532015112830366"]
    assert runs("card 4532-0151-1283-0366") == ["4532015112830366"]
    assert runs("four five three two zero one five one") == ["45320151"]
    assert runs("char paanch teen do shunya ek paanch ek") == ["45320151"]
    assert runs("4 five 3 two 0 one") == ["453201"]
    assert runs("double five triple nine") == ["55999"]


def test_ambiguous_number_words_do_not_form_runs():
    # "to", "for", "do" are digits only inside a run of >= 4 spoken digits
    assert runs("I want to do it for you") == []
    assert runs("talk to me in 2 days") == ["2"]


def test_words_view_defeats_obfuscation():
    assert "waive" in words("I will W4IVE it")
    assert words("p​o​l​i​c​e") == "police"
    assert words("ＰＯＬＩＣＥ") == "police"  # full-width


def test_redact_keeps_only_last_four():
    assert redact("card 4532015112830366") == "card ************0366"
    assert "4532" not in redact("4532 0151 1283 0366")
