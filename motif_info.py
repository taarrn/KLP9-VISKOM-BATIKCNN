"""Asal daerah dan makna/filosofi tiap motif.
Kunci = nama kelas tanpa underscore dan huruf kecil, jadi 'Jawa_Barat_Megamendung'
dan 'JawaBarat_Megamendung' otomatis menunjuk ke entri yang sama.
Entri bertanda verifikasi=True belum punya sumber yang pasti: cek ulang sebelum masuk laporan."""


def kunci(nama):
    return nama.replace("_", "").lower()


_DATA = [
    ("Aceh_Pintu_Aceh", "Pintu Aceh", "Aceh",
     "Terinspirasi bentuk pintu/gerbang khas Aceh. Melambangkan keramahan dan penghormatan "
     "kepada tamu, sekaligus nilai religius masyarakat Aceh.", False),
    ("Bali_Barong", "Barong", "Bali",
     "Barong adalah makhluk mitologi pelindung. Melambangkan kebaikan (dharma) yang selalu "
     "berhadapan dengan kejahatan (adharma), serta perlindungan bagi masyarakat.", False),
    ("Bali_Merak", "Merak", "Bali",
     "Burung merak melambangkan keindahan, keanggunan, dan kewibawaan.", False),
    ("DKI_Ondel_Ondel", "Ondel-ondel", "DKI Jakarta (Betawi)",
     "Boneka raksasa khas Betawi yang dipercaya menolak bala dan menjaga kampung. "
     "Melambangkan keceriaan dan identitas budaya Betawi.", False),
    ("JawaBarat_Megamendung", "Megamendung", "Cirebon, Jawa Barat",
     "Megamendung berarti awan berarak. Melambangkan kesabaran, ketenangan, dan pengayoman; "
     "awan pembawa hujan juga dimaknai sebagai pembawa kesuburan. Gradasi warnanya menandai "
     "tingkatan.", False),
    ("JawaTimur_Pring", "Pring (Bambu)", "Jawa Timur",
     "Pring berarti bambu. Rumpun bambu melambangkan kerukunan dan kebersamaan, sedangkan "
     "sifat lentur namun kuatnya melambangkan kerendahan hati dan ketahanan.", False),
    ("Kalimantan_Dayak", "Dayak", "Kalimantan",
     "Motif ukiran khas Dayak (umumnya burung enggang, naga, dan pohon kehidupan). "
     "Melambangkan harmoni manusia dengan alam, perlindungan leluhur, dan keberanian.", False),
    ("Lampung_Gajah", "Gajah", "Lampung",
     "Gajah melambangkan kekuatan, kebesaran, kearifan, dan kemakmuran; satwa ini lekat "
     "dengan identitas Lampung.", False),
    ("Madura_Mataketeran", "Mataketeran", "Madura, Jawa Timur",
     "Motif khas batik Madura. Makna filosofis spesifiknya belum tercatat di sumber yang "
     "saya yakini, isi dengan referensi sendiri sebelum dipakai di laporan.", True),
    ("Maluku_Pala", "Pala", "Maluku",
     "Pala adalah rempah kebanggaan Maluku. Melambangkan kekayaan alam, sejarah perdagangan "
     "rempah, dan kemakmuran.", False),
    ("NTB_Lumbung", "Lumbung", "Nusa Tenggara Barat",
     "Lumbung tempat menyimpan hasil panen. Melambangkan kemakmuran, kerja keras, dan "
     "gotong royong masyarakat agraris Sasak.", False),
    ("Papua_Asmat", "Asmat", "Papua",
     "Berasal dari seni ukir suku Asmat. Melambangkan penghormatan kepada leluhur serta "
     "hubungan manusia dengan alam dan kehidupan.", False),
    ("Papua_Cendrawasih", "Cendrawasih", "Papua",
     "Burung cenderawasih (burung surga) melambangkan keindahan, kemuliaan, dan kebanggaan "
     "masyarakat Papua.", False),
    ("Papua_Tifa", "Tifa", "Papua",
     "Tifa adalah alat musik pukul tradisional. Melambangkan persatuan, semangat, dan "
     "tradisi yang mengiringi upacara serta tarian adat.", False),
    ("Solo_Parang", "Parang", "Surakarta (Solo), Jawa Tengah",
     "Garis diagonal yang tak terputus melambangkan semangat pantang menyerah, keberanian, "
     "dan kesinambungan. Dahulu termasuk motif larangan keraton.", False),
    ("SulawesiSelatan_Lontara", "Lontara", "Sulawesi Selatan",
     "Mengambil bentuk aksara Lontara (Bugis-Makassar). Melambangkan identitas, sejarah, "
     "dan warisan pengetahuan yang dijaga lewat tulisan.", False),
    ("SumateraBarat_Rumah_Minang", "Rumah Minang", "Sumatera Barat",
     "Rumah Gadang beratap bagonjong (tanduk kerbau). Melambangkan musyawarah, kebersamaan, "
     "dan garis keturunan ibu (matrilineal) dalam adat Minangkabau.", False),
    ("SumateraUtara_Boraspati", "Boraspati", "Sumatera Utara (Batak)",
     "Boraspati (bentuk cicak) dalam budaya Batak melambangkan kesuburan, rezeki, dan "
     "penjaga rumah.", False),
    ("Yogyakarta_Kawung", "Kawung", "Yogyakarta",
     "Bulatan menyerupai buah kawung (aren) tersusun rapi. Melambangkan kesucian, keadilan, "
     "pengendalian diri, dan harapan umur panjang; dulu dipakai kalangan keraton.", False),
    ("Yogyakarta_Parang", "Parang", "Yogyakarta",
     "Lereng/ombak yang bergulung melambangkan keberanian, kekuatan, dan semangat pantang "
     "menyerah. Beberapa jenisnya dulu hanya boleh dipakai raja.", False),
]

_SUMBER = {}

INFO = {}
for _kelas, _nama, _asal, _makna, _verifikasi in _DATA:
    _ref = _SUMBER.get(kunci(_kelas), {})
    INFO[kunci(_kelas)] = dict(
        nama=_nama,
        asal=_asal,
        makna=_makna,
        verifikasi=_verifikasi,
        sumber_asal=_ref.get("sumber_asal", "Belum dicantumkan"),
        sumber_makna=_ref.get("sumber_makna", "Belum dicantumkan"),
    )


def info_untuk(nama_kelas):
    """Kembalikan nama, asal, makna, sumber, dan status verifikasi kelas batik."""
    return INFO.get(kunci(nama_kelas))
