"""Gold Standard evaluation suite (150 stratified cases) for IndoSlang-NLP.

Evaluates Exact Sentence Match, Token-Level Accuracy, 95% Wilson Confidence
Interval, and mode comparison (conservative vs context_aware) across 6 categories:
  1. Social Media & Gen-Z Slang (30)
  2. E-Commerce & Product Reviews (25)
  3. Live-Commerce & ASR Transcripts (25)
  4. Regional Slang & Colloquialisms (25)
  5. Context-Aware Disambiguation & Protected Tokens (25)
  6. Leetspeak, Elongation, Reduplication & PII Edge Cases (20)
"""

from __future__ import annotations

import io
import math
import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (io.UnsupportedOperation, AttributeError):
        pass

from indoslang import IndoNormalizer

# Format: (category, raw_text, expected_text)
GOLD_DATASET: list[tuple[str, str, str]] = [
    # --- 1. Social Media & Gen-Z Slang (30) ---
    ("social_genz", "gw mager bangeeet, bsk ktmuan yaa", "saya malas gerak banget, besok ketemuan ya"),
    ("social_genz", "jgn lupa kabarin klo sdh nyampe", "jangan lupa kabari kalau sudah sampai"),
    ("social_genz", "dia redflag bgt sih", "dia tanda bahaya banget sih"),
    ("social_genz", "cowok itu greenflag bgt", "cowok itu tanda baik banget"),
    ("social_genz", "jujurly aku capek bgt", "sejujurnya aku capek banget"),
    ("social_genz", "menyala abangkuh keren abis", "luar biasa keren keren habis"),
    ("social_genz", "gass kita jalan bsk", "ayo mulai kita jalan besok"),
    ("social_genz", "ngab santai aja dulu", "bang santai saja dulu"),
    ("social_genz", "cihuy akhirnya libur jg", "asyik akhirnya libur juga"),
    ("social_genz", "bjir kaget bgt gw", "astaga kaget banget saya"),
    ("social_genz", "kucingnya gemoy bgt ya", "kucingnya menggemaskan banget ya"),
    ("social_genz", "makasih bnyk atas infonya", "terima kasih banyak atas informasinya"),
    ("social_genz", "gapapa bsk aja yaa", "tidak apa-apa besok saja ya"),
    ("social_genz", "mana ada yg kek gini", "mana ada yang seperti ini"),
    ("social_genz", "ak udh mkn tp msh laper", "aku sudah makan tetapi masih lapar"),
    ("social_genz", "blm bisa ikut krn sibuk", "belum bisa ikut karena sibuk"),
    ("social_genz", "ngl filmnya seru bgt", "tidak bohong filmnya seru banget"),
    ("social_genz", "brb mau ambil minum dl", "segera kembali mau ambil minum dulu"),
    ("social_genz", "sori bgt baru bales", "maaf banget baru balas"),
    ("social_genz", "tolong blz pesan gw ya", "tolong balas pesan saya ya"),
    ("social_genz", "infokan tempat makan enak", "beri tahu tempat makan enak"),
    ("social_genz", "waktunya mepet bgt nih", "waktunya hampir habis waktu nih"),
    ("social_genz", "suasananya syahdu bgt", "suasananya tenang dan indah banget"),
    ("social_genz", "dia sdh moveon skrg", "dia sudah melupakan masa lalu sekarang"),
    ("social_genz", "sultan mah bebas belanja", "orang kaya mah bebas belanja"),
    ("social_genz", "mabar santai yg penting seru", "main bareng santai yang penting seru"),
    ("social_genz", "parahmen kelakuannya", "keterlaluan kelakuannya"),
    ("social_genz", "tmi banget info itu", "terlalu banyak informasi banget info itu"),
    ("social_genz", "oot sebentar ya gaes", "keluar topik sebentar ya teman-teman"),
    ("social_genz", "aku msh di jalan otw", "aku masih di jalan sedang menuju lokasi"),

    # --- 2. E-Commerce & Product Reviews (25) ---
    ("ecommerce", "produknya bgs bgt bangeeet", "produknya bagus banget"),
    ("ecommerce", "pelayanan kureeenggg bgt", "pelayanan kurang banget"),
    ("ecommerce", "BARANGNYA BAGUS BGT!!", "barangnya bagus banget!"),
    ("ecommerce", "pengiriman cepet bgt mantap", "pengiriman cepat banget mantap"),
    ("ecommerce", "minta resi dong min", "minta nomor resi pengiriman dong admin"),
    ("ecommerce", "mau ajukan retur barang", "mau ajukan pengembalian barang barang"),
    ("ecommerce", "bisa bayar via qris kan", "bisa bayar via pembayaran qris kan"),
    ("ecommerce", "transfer ke va aja kak", "transfer ke virtual account saja kak"),
    ("ecommerce", "seller fastresp dan ramah", "penjual respons cepat dan ramah"),
    ("ecommerce", "toko ini slowresp bgt", "toko ini respons lambat banget"),
    ("ecommerce", "minbel berapa buat freeong", "minimal belanja berapa buat gratis ongkos kirim"),
    ("ecommerce", "barangnya ori gak sih", "barangnya asli tidak sih"),
    ("ecommerce", "kualitas bagus sesuai realpict", "kualitas bagus sesuai foto asli"),
    ("ecommerce", "rekomen bgt buat pemula", "sangat direkomendasikan banget buat pemula"),
    ("ecommerce", "recomended bgt seller amanah", "direkomendasikan banget penjual terpercaya"),
    ("ecommerce", "harga miring kualitas mantap", "harga murah kualitas mantap"),
    ("ecommerce", "banting harga hari ini", "diskon besar hari ini"),
    ("ecommerce", "bintang 5 buat tokonya", "penilaian sangat baik buat tokonya"),
    ("ecommerce", "no tipu barang sesuai", "tanpa penipuan barang sesuai"),
    ("ecommerce", "ready stok siap kirim", "stok tersedia siap kirim"),
    ("ecommerce", "maaf sudah soldout kak", "maaf sudah habis terjual kak"),
    ("ecommerce", "sistem pre order 7 hari", "sistem pesan di muka 7 hari"),
    ("ecommerce", "bisa dp dulu gak", "bisa uang muka dulu tidak"),
    ("ecommerce", "bisa codan di stasiun", "bisa bayar di tempat di stasiun"),
    ("ecommerce", "kualitas kw kurang bagus", "kualitas tiruan kurang bagus"),

    # --- 3. Live-Commerce & ASR Transcripts (25) ---
    ("live_commerce", "buruan co ya kak", "segera checkout ya kak"),
    ("live_commerce", "gas co sekarang mumpung promo", "segera checkout sekarang mumpung promo"),
    ("live_commerce", "stok tipis jangan kehabisan", "stok hampir habis jangan kehabisan"),
    ("live_commerce", "spill dong warnanya kak", "bocorkan informasinya warnanya kak"),
    ("live_commerce", "spill link etalase 1", "bagikan tautannya etalase 1"),
    ("live_commerce", "cek keranjang kuning sekarang", "cek keranjang kuning sekarang"),
    ("live_commerce", "racun tiktok wajib punya", "rekomendasi viral tiktok wajib punya"),
    ("live_commerce", "racun shopee murah meriah", "rekomendasi viral shopee murah meriah"),
    ("live_commerce", "gercep bgt mumpung diskon", "gerak cepat banget mumpung diskon"),
    ("live_commerce", "auto co kalau harga segini", "otomatis checkout kalau harga segini"),
    ("live_commerce", "promo gratis ongkir hari ini", "promo gratis ongkos kirim hari ini"),
    ("live_commerce", "langsung checkot aja kak", "langsung checkout saja kak"),
    ("live_commerce", "jangan lupa klaim vcr", "jangan lupa klaim voucher"),
    ("live_commerce", "beli satu gratis satu bogo", "beli satu gratis satu beli satu gratis satu"),
    ("live_commerce", "paket bandling lebih hemat", "paket bundling lebih hemat"),
    ("live_commerce", "flashsale mulai jam 8", "penjualan kilat mulai jam 8"),
    ("live_commerce", "harga murmer kualitas bagus", "harga murah meriah kualitas bagus"),
    ("live_commerce", "jualan lagi gacor bgt", "jualan lagi laris manis banget"),
    ("live_commerce", "iklan boncos hari ini", "iklan rugi hari ini"),
    ("live_commerce", "masuk fyp malam ini", "masuk halaman rekomendasi malam ini"),
    ("live_commerce", "co skrg sebelum naik", "checkout sekarang sebelum naik"),
    ("live_commerce", "spil bahannya dong kak", "tunjukkan bahannya dong kak"),
    ("live_commerce", "gk perlu ragu kak", "tidak perlu ragu kak"),
    ("live_commerce", "ngga nyesel beli ini", "tidak menyesal beli ini"),
    ("live_commerce", "order sebelum jam 4", "pesan sebelum jam 4"),

    # --- 4. Regional Slang & Colloquialisms (25) ---
    ("regional", "piye kabare rek", "bagaimana kabare teman"),
    ("regional", "ora popo santai ae", "tidak popo santai saja"),
    ("regional", "kowe mau makan opo", "kamu mau makan apa"),
    ("regional", "ndak usah bingung ya", "tidak usah bingung ya"),
    ("regional", "wes mangan opo durung", "sudah makan apa belum"),
    ("regional", "iso bantu aku gak", "bisa bantu aku tidak"),
    ("regional", "mangan enak di warung", "makan enak di warung"),
    ("regional", "aku pengen turu dulu", "aku ingin tidur dulu"),
    ("regional", "suwun ya bantuannya", "terima kasih ya bantuannya"),
    ("regional", "matur nuwun sanget", "terima kasih sangat"),
    ("regional", "naon atuh ribut terus", "apa dong ribut terus"),
    ("regional", "kumaha kabarna euy", "bagaimana kabarna kawan"),
    ("regional", "teuing atuh aku lupa", "tidak tahu dong aku lupa"),
    ("regional", "urang mah setuju wae", "saya mah setuju saja"),
    ("regional", "ente dari mana aja", "kamu dari mana saja"),
    ("regional", "ane kagak ikutan dah", "saya tidak ikutan sudah"),
    ("regional", "harga kopi cuma ceban", "harga kopi cuma sepuluh ribu"),
    ("regional", "parkir motor goceng", "parkir motor lima ribu"),
    ("regional", "kembaliannya gope aja", "kembaliannya lima ratus saja"),
    ("regional", "jajan kue cepek", "jajan kue seratus"),
    ("regional", "ondeh rancak bgt bajunya", "aduh bagus banget bajunya"),
    ("regional", "masakan padang lamak bgt", "masakan padang enak banget"),
    ("regional", "ngapa sih ribut mulu", "mengapa sih ribut melulu"),
    ("regional", "beneran nih gak bohong", "sungguhan nih tidak bohong"),
    ("regional", "geulis pisan teh", "cantik sekali kak"),

    # --- 5. Context-Aware Disambiguation & Protected Tokens (25) ---
    ("context_protected", "cm kamu yg bs ngertiin gw", "cuma kamu yang bisa mengerti saya"),
    ("context_protected", "jarak 5 cm", "jarak 5 cm"),
    ("context_protected", "panjang meja 120 cm", "panjang meja 120 cm"),
    ("context_protected", "aku cm punya satu tiket", "aku cuma punya satu tiket"),
    ("context_protected", "isi botol serum 30 ml", "isi botol serum 30 ml"),
    ("context_protected", "yuk mabar ml bareng", "yuk mabar mobile legends bareng"),
    ("context_protected", "ganti pp baru yuk", "ganti profile picture baru yuk"),
    ("context_protected", "tiket pp jakarta bali", "tiket pulang-pergi jakarta bali"),
    ("context_protected", "anak sma kelas ipa", "anak sekolah menengah atas kelas ipa"),
    ("context_protected", "pergi sma kamu nanti", "pergi sama kamu nanti"),
    ("context_protected", "admin akun sm kantor", "admin akun social media kantor"),
    ("context_protected", "jalan sm dia sore", "jalan sama dia sore"),
    ("context_protected", "jadwal dr. andi di klinik", "jadwal dr. andi di klinik"),
    ("context_protected", "baru pulang dr kantor tadi", "baru pulang dari kantor tadi"),
    ("context_protected", "monitor lg ultragear bagus", "monitor lg ultragear bagus"),
    ("context_protected", "aku lg makan siang", "aku lagi makan siang"),
    ("context_protected", "transfer BCA no wa 08123456789", "transfer BCA nomor whatsapp <PHONE>"),
    ("context_protected", "100rb tahun 2024 mp4", "100rb tahun 2024 mp4"),
    ("context_protected", "resolusi 4k dan file mp3", "resolusi 4k dan file mp3"),
    ("context_protected", "diskon 3x lebih hemat", "diskon 3x lebih hemat"),
    ("context_protected", "virus covid19 tahun 2020", "virus covid19 tahun 2020"),
    ("context_protected", "kirim data via BRI", "kirim data via BRI"),
    ("context_protected", "saldo rekening BNI aman", "saldo rekening BNI aman"),
    ("context_protected", "harga promo 50k saja", "harga promo 50k saja"),
    ("context_protected", "uji head to head h2h", "uji head to head h2h"),

    # --- 6. Leetspeak, Elongation, Reduplication & PII Edge Cases (20) ---
    ("robustness", "WOII @budi_99 jgn mager bangeeettt", "woi <USER> jangan malas gerak banget"),
    ("robustness", "buku2 dan temen2nya pd ngumpul", "buku-buku dan teman-temannya pada berkumpul"),
    ("robustness", "saat itu maaaaf bgt", "saat itu maaf banget"),
    ("robustness", "g!la sih b0d0h bgt t0x1c", "gila sih bodoh banget toxic"),
    ("robustness", "bangeeeettt enak bgt", "banget enak banget"),
    ("robustness", "saaattt hujan deras", "saat hujan deras"),
    ("robustness", "temen2 lama pd datang", "teman-teman lama pada datang"),
    ("robustness", "hubungi (0812) 3456-7890 ya", "hubungi <PHONE> ya"),
    ("robustness", "wa ke 0812.3456.7890 segera", "whatsapp ke <PHONE> segera"),
    ("robustness", "kirim email ke user@example.com", "kirim email ke <EMAIL>"),
    ("robustness", "NIK: 3201234567890123 terdaftar", "nik: <ID_NUMBER> terdaftar"),
    ("robustness", "telp (+62) 812-3456-7890", "telepon <PHONE>"),
    ("robustness", "halo @ani_2025 apa kabar", "halo <USER> apa kabar"),
    ("robustness", "mantaaaapppp bangeeeetttt", "mantap banget"),
    ("robustness", "parahhh bgt dah", "parah banget sudah"),
    ("robustness", "kereeennn abissss", "keren habis"),
    ("robustness", "bgs bgt????", "bagus banget?"),
    ("robustness", "seruuu bgt!!!!", "seru banget!"),
    ("robustness", "𝗕𝗔𝗡𝗚𝗘𝗧 keren", "banget keren"),
    ("robustness", "anak2 suka main bola", "anak-anak suka main bola"),

    # --- 7. Extended v3.0.0 Code-Switching, Homographs & Morphology (50) ---
    ("v3_extended", "gw cuma mau review singkat", "saya cuma mau review singkat"),
    ("v3_extended", "harga 100rb dapet 2 botol 30 ml", "harga 100rb dapat 2 botol 30 ml"),
    ("v3_extended", "panjang kabel sekitar 150 cm", "panjang kabel sekitar 150 cm"),
    ("v3_extended", "aku cm bisa hadir sebentar", "aku cuma bisa hadir sebentar"),
    ("v3_extended", "sisa stok cm dua buah", "sisa stok cuma dua buah"),
    ("v3_extended", "beli tv lg oled baru", "beli tv lg oled baru"),
    ("v3_extended", "kulkas lg inverter hemat listrik", "kulkas lg inverter hemat listrik"),
    ("v3_extended", "merek lg terkenal awet", "merek lg terkenal awet"),
    ("v3_extended", "dia lg sibuk kerja di kantor", "dia lagi sibuk kerja di kantor"),
    ("v3_extended", "toko lg promo besar malam ini", "toko lagi promo besar malam ini"),
    ("v3_extended", "konsultasi dr. budi di rs", "konsultasi dr. budi di rs"),
    ("v3_extended", "resep dr. siti sangat jelas", "resep dr. siti sangat jelas"),
    ("v3_extended", "paket dikirim dr bandung pagi", "paket dikirim dari bandung pagi"),
    ("v3_extended", "asal barang dr surabaya asli", "asal barang dari surabaya asli"),
    ("v3_extended", "tiket pp surabaya bali murah", "tiket pulang pergi surabaya bali murah"),
    ("v3_extended", "foto pp ig kamu keren", "foto profile picture instagram kamu keren"),
    ("v3_extended", "pasang pp baru di wa", "pasang profile picture baru di whatsapp"),
    ("v3_extended", "lulusan sma negeri favorit", "lulusan sekolah menengah atas negeri favorit"),
    ("v3_extended", "seragam sma masih rapi", "seragam sekolah menengah atas masih rapi"),
    ("v3_extended", "makan siang sma teman kantor", "makan siang sama teman kantor"),
    ("v3_extended", "ngumpul sma keluarga weekend", "berkumpul sama keluarga weekend"),
    ("v3_extended", "tim sm specialist sangat aktif", "tim social media specialist sangat aktif"),
    ("v3_extended", "strategi sm agency keren", "strategi social media agency keren"),
    ("v3_extended", "ketemu sm klien siang ini", "ketemuan sama klien siang ini"),
    ("v3_extended", "main ml mythic bareng tim", "main mobile legends mythic bareng tim"),
    ("v3_extended", "netto parfum 50 ml asli", "netto parfum 50 ml asli"),
    ("v3_extended", "isi kemasan 250 ml murah", "isi kemasan 250 ml murah"),
    ("v3_extended", "tebal buku 3 cm saja", "tebal buku 3 cm saja"),
    ("v3_extended", "diameter piring 24 cm pas", "diameter piring 24 cm pas"),
    ("v3_extended", "lebar meja 80 cm kokoh", "lebar meja 80 cm kokoh"),
    ("v3_extended", "tinggi rak 180 cm kuat", "tinggi rak 180 cm kuat"),
    ("v3_extended", "promo live hanya hari ini", "promo live hanya hari ini"),
    ("v3_extended", "roas naik tapi ctr turun", "roas naik tetapi ctr turun"),
    ("v3_extended", "gmv bulan ini tembus target", "gmv bulan ini tembus target"),
    ("v3_extended", "content creator harus punya hook", "content creator harus punya hook"),
    ("v3_extended", "checkout sekarang sebelum soldout", "checkout sekarang sebelum habis terjual"),
    ("v3_extended", "sistem qris lebih cepat aman", "sistem pembayaran qris lebih cepat aman"),
    ("v3_extended", "no resi belum masuk kak", "nomor nomor resi pengiriman belum masuk kakak"),
    ("v3_extended", "bisa retur kalau rusak kak", "bisa pengembalian barang kalau rusak kakak"),
    ("v3_extended", "ongkir murah kirim cepat", "ongkos kirim murah kirim cepat"),
    ("v3_extended", "topup diamond ml cepat masuk", "topup diamond mobile legends cepat masuk"),
    ("v3_extended", "mabar ml seru banget", "main bareng mobile legends seru banget"),
    ("v3_extended", "jgn lupa follow akun kami", "jangan lupa ikuti akun kami"),
    ("v3_extended", "tks bgt sudah order", "terima kasih banget sudah pesan"),
    ("v3_extended", "sy sdh tf ke va", "saya sudah transfer ke virtual account"),
    ("v3_extended", "brg sdh smpe dgn aman", "barang sudah sampai dengan aman"),
    ("v3_extended", "kualitas sgt bgs dan awet", "kualitas sangat bagus dan awet"),
    ("v3_extended", "harga 50k dapat gratis ongkir", "harga 50k dapat gratis ongkos kirim"),
    ("v3_extended", "kirim pdf laporan 2026", "kirim pdf laporan 2026"),
    ("v3_extended", "video 4k mp4 siap tayang", "video 4k mp4 siap tayang"),
]


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute 95% Wilson score confidence interval (percentages)."""
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0))


def evaluate_mode(name: str, normalizer: IndoNormalizer) -> dict[str, float]:
    total_sent = len(GOLD_DATASET)
    exact_matches = 0
    total_tokens = 0
    correct_tokens = 0
    cat_stats: dict[str, list[int]] = {}

    for cat, raw, expected in GOLD_DATASET:
        pred = normalizer.normalize(raw).strip()
        exp = expected.strip()
        cat_stats.setdefault(cat, [0, 0])
        cat_stats[cat][1] += 1
        if pred == exp:
            exact_matches += 1
            cat_stats[cat][0] += 1

        exp_toks = exp.split()
        pred_toks = pred.split()
        total_tokens += len(exp_toks)
        for pt, et in zip(pred_toks, exp_toks):
            if pt == et:
                correct_tokens += 1

    lo, hi = wilson_ci(exact_matches, total_sent)
    exact_pct = (exact_matches / total_sent) * 100.0
    tok_pct = (correct_tokens / total_tokens) * 100.0 if total_tokens else 0.0

    print(f"\n[{name}]")
    print(f"  Exact Match : {exact_matches}/{total_sent} ({exact_pct:.1f}%, 95% CI: {lo:.1f}%-{hi:.1f}%)")
    print(f"  Token Acc   : {correct_tokens}/{total_tokens} ({tok_pct:.1f}%)")
    for cat, (ok, n) in cat_stats.items():
        print(f"    - {cat:<20}: {ok:2d}/{n:2d} ({(ok / n) * 100.0:5.1f}%)")

    return {"exact_pct": exact_pct, "tok_pct": tok_pct, "lo": lo, "hi": hi}


def evaluate() -> None:
    print("=" * 72)
    print(f" IndoSlang-NLP Gold Standard Evaluation ({len(GOLD_DATASET)} stratified cases)")
    print("=" * 72)
    evaluate_mode(
        "conservative",
        IndoNormalizer(ambiguity_mode="conservative", deduplicate_words=True),
    )
    evaluate_mode(
        "context_aware (rule)",
        IndoNormalizer(ambiguity_mode="context_aware", deduplicate_words=True, disambiguator="rule"),
    )
    evaluate_mode(
        "context_aware (ngram)",
        IndoNormalizer(ambiguity_mode="context_aware", deduplicate_words=True, disambiguator="ngram"),
    )
    print("=" * 72)


if __name__ == "__main__":
    evaluate()
