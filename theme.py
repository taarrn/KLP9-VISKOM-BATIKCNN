"""Palet warna aplikasi. Empat warna utama dari brief, sisanya turunan tint/shade."""

TEAL = "#005F5F"      # warna utama: judul, tab aktif, tombol sekunder
SLATE = "#6A5ACD"     # aksen: bar, slider, chip
STONE = "#E2E2D9"     # latar halaman
BURNT = "#CC5500"     # aksi utama + angka persen

# turunan
TEAL_GELAP = "#004747"     # hover teal
SLATE_GELAP = "#5546B3"    # hover slate
BURNT_GELAP = "#A84600"    # hover orange
KARTU = "#F3F3EE"          # permukaan kartu (lebih terang dari STONE)
GARIS = "#CBCBBF"          # garis tipis / track
STONE_GELAP = "#D3D3C8"    # area preview
TEKS = "#142F2E"
TEKS_PUDAR = "#55625F"
GALAT = "#9B3D00"          # teks galat (kontras tinggi di atas STONE/KARTU)
PUTIH = "#FFFFFF"


def hex_ke_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def gelap(hex_, f=0.85):
    r, g, b = hex_ke_rgb(hex_)
    return "#%02x%02x%02x" % (int(r * f), int(g * f), int(b * f))


def _lum(h):
    def c(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = hex_ke_rgb(h)
    return 0.2126 * c(r) + 0.7152 * c(g) + 0.0722 * c(b)


def kontras(a, b):
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)
