"""Unit tests for PIIMasker."""

from indoslang.pii import PIIMasker, is_valid_nik_structure, luhn_checksum_valid


def test_mask_phone_numbers():
    masker = PIIMasker()
    assert masker.mask("hubungi 08123456789 ya") == "hubungi <PHONE> ya"
    assert masker.mask("kontak +6281234567890 segera") == "kontak <PHONE> segera"
    assert masker.mask("wa ke 0812-3456-7890 ya") == "wa ke <PHONE> ya"
    assert masker.mask("telp (0812) 3456-7890") == "telp <PHONE>"
    assert masker.mask("int (+62) 812-3456-7890") == "int <PHONE>"
    assert masker.mask("dot 0812.3456.7890 ok") == "dot <PHONE> ok"


def test_mask_email():
    masker = PIIMasker()
    assert masker.mask("kirim ke user@example.com terima kasih") == "kirim ke <EMAIL> terima kasih"
    assert masker.mask("kontak: budi.santoso99@gmail.co.id") == "kontak: <EMAIL>"


def test_mask_user_mention():
    masker = PIIMasker()
    assert masker.mask("halo @budi_99 apa kabar") == "halo <USER> apa kabar"
    assert masker.mask("@jokowi @prabowo") == "<USER> <USER>"


def test_mask_nik():
    masker = PIIMasker()
    # 16-digit ID
    assert masker.mask("NIK: 3201234567890123 terdaftar") == "NIK: <ID_NUMBER> terdaftar"
    # Less than 16 digits should not match NIK
    assert masker.mask("angka: 12345678") == "angka: 12345678"


def test_nik_structural_validation_and_strict_mode():
    assert is_valid_nik_structure("3578011508950002") is True
    assert is_valid_nik_structure("3578015508950002") is True  # Female (+40)
    assert is_valid_nik_structure("9999999999999999") is False
    assert is_valid_nik_structure("3578011508950000") is False  # Zero serial

    strict_masker = PIIMasker(strict_nik=True)
    # Invalid non-NIK 16-digit order number without cue is kept
    assert strict_masker.mask("order 9999999999999999 selesai") == "order 9999999999999999 selesai"
    # Valid NIK structure is masked even without cue
    assert strict_masker.mask("data 3578011508950002 masuk") == "data <ID_NUMBER> masuk"
    # Explicit NIK cue is masked
    assert strict_masker.mask("NIK: 3201234567890123 terdaftar") == "NIK: <ID_NUMBER> terdaftar"


def test_nik_vs_luhn_card_disambiguation():
    # Find a valid Jawa Timur (35xx) NIK that also passes Luhn checksum
    jatim_nik = None
    for s in range(1, 100):
        cand = f"357801150895{s:04d}"
        if luhn_checksum_valid(cand):
            jatim_nik = cand
            break
    assert jatim_nik is not None

    masker = PIIMasker()
    assert masker.mask(f"NIK {jatim_nik}") == "NIK <ID_NUMBER>"
    assert masker.mask(f"bayar kartu {jatim_nik}") == "bayar kartu <ACCOUNT>"


def test_mask_npwp_opt_in():
    text = "NPWP 01.234.567.8-901.000 terdaftar"
    assert PIIMasker().mask(text) == text
    assert PIIMasker(mask_npwp=True).mask(text) == "NPWP <TAX_ID> terdaftar"


def test_luhn_and_card_masking():
    # Valid Luhn dummy card number: 4532015112830366
    valid_card = "4532015112830366"
    assert luhn_checksum_valid(valid_card) is True
    assert luhn_checksum_valid("1234567812345678") is False

    masker = PIIMasker()
    text = f"bayar kartu {valid_card} ya"
    assert masker.mask(text) == "bayar kartu <ACCOUNT> ya"
