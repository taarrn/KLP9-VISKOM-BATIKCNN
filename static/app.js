/* Batik Scan, sisi halaman. Semua pembacaan motif dan pemasangan baju terjadi di server (Python);
   halaman hanya mengirim gambar dan menampilkan hasil. */
"use strict";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const WARNA = ["#BF4530", "#2A3E3F", "#F6D69B", "#712F23", "#8A6A1F"];
const TEKS_WARNA = ["#fff", "#F6D69B", "#452C27", "#F6D69B", "#fff"];
const BANTU = {
  banyak: "Seluruh gambar dibaca. Cocok kalau ada beberapa kain dalam satu foto.",
  satu: "Hanya kotak di tengah yang dibaca. Cocok untuk satu kain yang memenuhi gambar.",
};

const st = {
  tab: "deteksi", modeDet: "banyak", model: "memuat", ambang: 0.45,
  pose: { siap: true, status: "" }, kain: [], temuan: [], aktif: 0, fileDet: null,
  cam: { stream: null, on: false, mode: null, token: 0 },
  t: { badan: "pria", lengan: "pendek", gabung: false, skala: 1, maks: 3, bergilir: true, utama: 0,
       foto: false, hasil: false },
};

/* ---------- pembantu ---------- */
const tidur = ms => new Promise(r => setTimeout(r, ms));
function notis(id, teks, jenis = "") { const e = $(id); e.textContent = teks; e.className = "notis " + jenis; }
async function api(url, opt) {
  let r;
  try { r = await fetch(url, opt); } catch { throw new Error("Server tidak menjawab. Pastikan python app.py masih berjalan."); }
  if (!r.ok) {
    let pesan = "Terjadi kesalahan.";
    try { pesan = (await r.json()).galat || pesan; } catch {}
    throw new Error(pesan);
  }
  return r;
}
function paramTry(extra = {}) {
  const t = st.t;
  return new URLSearchParams({ badan: t.badan, lengan: t.lengan, gabung: t.gabung ? 1 : 0, skala: t.skala,
    maks: t.maks, bergilir: t.bergilir ? 1 : 0, utama: t.utama, ...extra }).toString();
}
function tampilBlob(img, blob) {
  const lama = img.dataset.url, url = URL.createObjectURL(blob);
  img.onload = () => { if (lama) URL.revokeObjectURL(lama); };
  img.dataset.url = url; img.src = url; img.hidden = false;
}

/* ---------- navigasi ---------- */
function tampil(tab) {
  stopKamera();
  st.tab = tab;
  $("#hal-deteksi").hidden = tab !== "deteksi";
  $("#hal-tryon").hidden = tab !== "tryon";
  $$(".langkah button").forEach(b => b.setAttribute("aria-current", b.dataset.tab === tab ? "step" : "false"));
  if (tab === "tryon") segarkanTry();
  window.scrollTo({ top: 0 });
}
$$(".langkah button").forEach(b => b.onclick = () => tampil(b.dataset.tab));
$("#btn-ke-tryon").onclick = () => tampil("tryon");

/* ---------- status server ---------- */
async function cekStatus() {
  try {
    const s = await (await fetch("/api/status")).json();
    st.model = s.model; st.ambang = s.ambang; st.pose = s.pose;
    if (s.jumlah_motif) $("#jml-motif").textContent = s.jumlah_motif;
    if (!st.kain.length && s.kain.length) st.kain = s.kain;
    aturTombol();
    if (s.model === "memuat") { $("#hasil-pesan").textContent = "Model sedang dimuat. Tombol aktif sebentar lagi."; setTimeout(cekStatus, 800); }
    else if (s.model === "galat") { $("#hasil-pesan").textContent = "Model belum siap."; notis("#notis-det", "Gagal memuat model: " + s.galat, "galat"); }
    else if (!st.temuan.length) $("#hasil-pesan").textContent = "Mulai dengan memilih foto kain di sebelah kiri.";
    if (s.model === "siap") setTimeout(cekStatus, 4000);
  } catch { setTimeout(cekStatus, 2000); }
}
function aturTombol() {
  const siap = st.model === "siap", kamDet = st.cam.on && st.cam.mode === "deteksi", kamTry = st.cam.on && st.cam.mode === "tryon";
  const ada = st.kain.length > 0;
  $("#btn-gambar").disabled = !siap;
  $("#btn-kam").disabled = !(siap || kamDet);
  $("#btn-tahan").disabled = !(kamDet && st.temuan.length);
  $("#btn-ke-tryon").disabled = !ada;
  $("#btn-foto").disabled = !ada;
  $("#btn-kam2").disabled = !(ada || kamTry);
  $("#btn-kain").disabled = !siap;
  $("#btn-padan").disabled = !ada;
  $("#btn-simpan").disabled = !st.t.hasil;
  $("#btn-kam").textContent = kamDet ? "Matikan kamera" : "Nyalakan kamera";
  $("#btn-kam2").textContent = kamTry ? "Matikan kamera" : "Nyalakan kamera";
}

/* ---------- kamera ---------- */
async function nyalakanKamera(mode) {
  const notisId = mode === "deteksi" ? "#notis-det" : "#notis-try";
  stopKamera();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 1280 } }, audio: false });
    const v = $("#det-video"); v.srcObject = stream; await v.play();
    st.cam = { stream, on: true, mode, token: st.cam.token + 1 };
  } catch (e) {
    const tolak = e && (e.name === "NotAllowedError" || e.name === "SecurityError");
    notis(notisId, tolak ? "Izin kamera ditolak. Klik ikon gembok di address bar, izinkan kamera, lalu coba lagi."
      : "Gagal membuka kamera. Tutup aplikasi lain yang memakai kamera, lalu coba lagi.", "galat");
    return false;
  }
  aturTombol();
  return true;
}
function stopKamera() {
  if (st.cam.stream) st.cam.stream.getTracks().forEach(t => t.stop());
  st.cam = { stream: null, on: false, mode: null, token: st.cam.token + 1 };
  const v = $("#det-video"); v.srcObject = null; v.hidden = true;
  aturTombol();
}
/* ambil frame kamera (dibalik seperti cermin) sebagai JPEG */
function ambilFrame(maks, mutu = 0.8) {
  const v = $("#det-video"), w0 = v.videoWidth, h0 = v.videoHeight;
  if (!w0) return Promise.resolve(null);
  const k = Math.min(1, maks / Math.max(w0, h0)), w = Math.round(w0 * k), h = Math.round(h0 * k);
  const c = ambilFrame.c || (ambilFrame.c = document.createElement("canvas"));
  c.width = w; c.height = h;
  const g = c.getContext("2d"); g.setTransform(-1, 0, 0, 1, w, 0); g.drawImage(v, 0, 0, w, h);
  return new Promise(r => c.toBlob(r, "image/jpeg", mutu));
}

/* ---------- langkah 1: deteksi ---------- */
function tampilkanGambarDet(url) {
  $("#det-kosong").hidden = true; $("#det-kanvas").hidden = false;
  $("#det-video").hidden = true;
  const img = $("#det-img"); img.src = url; img.hidden = false;
}
function bersihkanKotak() { $("#det-kotak").innerHTML = ""; }
function gambarKotak() {
  const w = $("#det-kotak"); w.innerHTML = "";
  st.temuan.forEach((t, i) => {
    const [x0, y0, x1, y1] = t.box, d = document.createElement("div");
    const ok = t.p >= st.ambang, w_ = i % WARNA.length;
    d.className = "kotak" + (i === st.aktif ? " aktif" : "") + (y0 < 0.06 ? " bawah" : "");
    d.style.cssText = `left:${x0 * 100}%;top:${y0 * 100}%;width:${(x1 - x0) * 100}%;height:${(y1 - y0) * 100}%;border-color:${WARNA[w_]}`;
    const l = document.createElement("i");
    l.textContent = `${i + 1}  ${ok ? t.nama : "Belum yakin"}  ${Math.round(t.p * 100)}%`;
    l.style.background = WARNA[w_]; l.style.color = TEKS_WARNA[w_];
    d.appendChild(l); w.appendChild(d);
  });
}
function isiPanel() {
  const t = st.temuan[st.aktif];
  $("#hasil-kosong").hidden = !!t; $("#hasil-isi").hidden = !t;
  if (!t) return;
  const ok = t.p >= st.ambang;
  $("#m-nama").textContent = ok ? t.nama : "Belum yakin";
  $("#m-asal").textContent = ok ? t.asal : "";
  $("#m-persen").textContent = Math.round(t.p * 100) + "%";
  $("#m-meter").style.width = Math.round(t.p * 100) + "%";
  $("#m-makna").textContent = ok ? t.makna : "Dekatkan kain, pastikan motif memenuhi kotak dan cahaya cukup.";
  $("#m-cek").hidden = !(ok && t.verifikasi);
  $("#m-top").innerHTML = t.top.map(x => `<div class="baris"><b>${esc(x.nama)}</b><span>${Math.round(x.p * 100)}%</span><div class="meter"><i style="width:${Math.round(x.p * 100)}%"></i></div></div>`).join("");
  $("#m-sumber").textContent = ok ? `Sumber asal: ${t.sumber_asal}. Sumber makna: ${t.sumber_makna}.` : "";
  const ul = $("#daftar-motif"); ul.innerHTML = "";
  if (st.temuan.length > 1) st.temuan.forEach((x, i) => {
    const li = document.createElement("li"), b = document.createElement("button");
    b.type = "button"; b.setAttribute("aria-pressed", i === st.aktif);
    b.innerHTML = `<span class="no" style="background:${WARNA[i % 5]};color:${TEKS_WARNA[i % 5]}">${i + 1}</span>${esc(x.p >= st.ambang ? x.nama : "Belum yakin")}`;
    b.onclick = () => { st.aktif = i; st.t.utama = Math.min(i, Math.max(0, st.kain.length - 1)); isiPanel(); gambarKotak(); };
    li.appendChild(b); ul.appendChild(li);
  });
}
function esc(s) { return String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

async function bacaGambar(file) {
  stopKamera();
  st.fileDet = file;
  tampilkanGambarDet(URL.createObjectURL(file));
  bersihkanKotak(); st.temuan = []; isiPanel();
  $("#hasil-pesan").textContent = "Membaca gambar…";
  notis("#notis-det", st.modeDet === "banyak" ? "Mencari motif di seluruh gambar…" : "Membaca kotak di tengah gambar…");
  const fd = new FormData(); fd.append("file", file); fd.append("mode", st.modeDet);
  try {
    const j = await (await api("/api/deteksi", { method: "POST", body: fd })).json();
    st.temuan = j.temuan; st.aktif = 0;
    if (j.yakin) { st.kain = j.kain; st.t.utama = 0; st.t.hasil = false; }
    isiPanel(); gambarKotak();
    const n = j.temuan.length;
    if (!j.yakin) notis("#notis-det", "Belum yakin. Kain sebelumnya (kalau ada) tetap dipakai. Dekatkan kain dan pastikan cahaya cukup.");
    else notis("#notis-det", n > 1 ? `${n} motif ditemukan. Pilih dari daftar di kanan. Kain siap dipakai di langkah 2.`
      : "1 motif ditemukan. Kain siap dipakai di langkah 2.", "ok");
  } catch (e) {
    $("#hasil-pesan").textContent = "Gagal membaca gambar.";
    notis("#notis-det", e.message, "galat");
  }
  aturTombol();
}
$("#btn-gambar").onclick = () => $("#in-gambar").click();
$("#det-kosong").onclick = () => { if (st.model === "siap") $("#in-gambar").click(); else notis("#notis-det", "Model masih dimuat. Coba lagi sebentar."); };
$("#in-gambar").onchange = e => { const f = e.target.files[0]; e.target.value = ""; if (f) bacaGambar(f); };

const stageDet = $("#stage-det");
["dragenter", "dragover"].forEach(ev => stageDet.addEventListener(ev, e => { e.preventDefault(); stageDet.classList.add("seret"); }));
["dragleave", "drop"].forEach(ev => stageDet.addEventListener(ev, e => { e.preventDefault(); stageDet.classList.remove("seret"); }));
stageDet.addEventListener("drop", e => { const f = e.dataTransfer.files[0]; if (f && st.model === "siap") bacaGambar(f); });

$$("input[name=mode-det]").forEach(r => r.onchange = () => {
  st.modeDet = r.value; $("#bantu-mode").textContent = BANTU[r.value];
  if (st.cam.on && st.cam.mode === "deteksi") { st.temuan = []; isiPanel(); bersihkanKotak(); fetch("/api/live/reset", { method: "POST" }); }
  else if (st.fileDet && st.model === "siap") bacaGambar(st.fileDet);
});

$("#btn-kam").onclick = async () => {
  if (st.cam.on && st.cam.mode === "deteksi") { stopKamera(); return; }
  if (!(await nyalakanKamera("deteksi"))) return;
  $("#det-kosong").hidden = true; $("#det-kanvas").hidden = false; $("#det-img").hidden = true; $("#det-video").hidden = false;
  st.temuan = []; isiPanel(); bersihkanKotak();
  $("#hasil-pesan").textContent = "Arahkan kamera ke kain.";
  notis("#notis-det", "Kamera menyala. Tekan “Tahan hasil” kalau motif sudah pas.");
  fetch("/api/live/reset", { method: "POST" });
  loopDeteksi(st.cam.token);
};
async function loopDeteksi(tok) {
  while (st.cam.on && st.cam.token === tok) {
    try {
      const b = await ambilFrame(640);
      if (!b) { await tidur(100); continue; }
      const j = await (await fetch("/api/live?mode=" + st.modeDet, { method: "POST", body: b })).json();
      if (st.cam.token !== tok) break;
      if (j.temuan) {
        st.temuan = j.temuan; if (st.aktif >= j.temuan.length) st.aktif = 0;
        isiPanel(); gambarKotak(); aturTombol();
        if (!j.temuan.length) $("#hasil-pesan").textContent = "Belum ada motif yang cukup yakin. Dekatkan kain.";
      }
    } catch { await tidur(500); }
    await tidur(30);
  }
}
$("#btn-tahan").onclick = async () => {
  if (!(st.cam.on && st.cam.mode === "deteksi")) return;
  const b = await ambilFrame(1280, 0.92);
  if (!b) return;
  bacaGambar(new File([b], "kamera.jpg", { type: "image/jpeg" }));
};

/* ---------- langkah 2: coba baju ---------- */
function segarkanKain() {
  const wrap = $("#swatch"); wrap.innerHTML = "";
  if (st.t.utama >= st.kain.length) st.t.utama = 0;
  st.kain.forEach((k, i) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "swatch"; b.setAttribute("role", "radio");
    b.setAttribute("aria-checked", i === st.t.utama); b.setAttribute("aria-label", `Kain ${i + 1}: ${k.nama}`);
    b.innerHTML = `<img src="${k.thumb}" alt="">` + (st.kain.length > 1 ? `<span class="no">${i + 1}</span>` : "");
    b.onclick = () => { st.t.utama = i; st.t.bergilir = false; $$("input[name=gilir]").forEach(r => r.checked = r.value === "0"); segarkanKain(); jadwalRender(); };
    wrap.appendChild(b);
  });
  const k = st.kain[st.t.utama];
  $("#kain-nama").textContent = k ? k.nama : "Belum ada kain";
  $("#kain-ket").textContent = k ? `${Math.round(k.p * 100)}% yakin` : "";
  $("#baris-gilir").hidden = st.kain.length < 2;
  aturTombol();
}
function segarkanTry() {
  segarkanKain();
  const ada = st.kain.length > 0;
  if (st.cam.on && st.cam.mode === "tryon") return;
  if (!ada) kosongTry("Belum ada kain", "Kenali motif dulu di langkah 1, atau pilih foto kain dengan tombol “Pilih kain lain”.");
  else if (!st.t.foto) kosongTry("Pilih foto atau nyalakan kamera", "Badan dari bahu sampai pinggul harus terlihat.");
  else renderFoto();
}
function kosongTry(judul, isi) {
  $("#try-judul").textContent = judul; $("#try-isi").textContent = isi;
  $("#try-kosong").hidden = false; $("#try-kanvas").hidden = true; $("#try-img").hidden = true;
  st.t.hasil = false; aturTombol();
}
function tampilHasilTry(blob, headers) {
  $("#try-kosong").hidden = true; $("#try-kanvas").hidden = false;
  tampilBlob($("#try-img"), blob);
  const orang = +headers.get("X-Orang"), status = decodeURIComponent(headers.get("X-Status") || "");
  st.t.hasil = orang > 0; 
  const panduan = headers.get("X-Pose") === "panduan";
  notis("#notis-try", panduan ? `Mode panduan: ${status}` : status, orang ? "ok" : "");
  aturTombol();
}
let _rj = null;
function jadwalRender() {
  if (st.cam.on && st.cam.mode === "tryon") return;       // kamera memakai pengaturan terbaru di frame berikutnya
  if (!st.t.foto) return;
  clearTimeout(_rj); _rj = setTimeout(renderFoto, 60);
}
async function renderFoto() {
  try {
    const r = await api("/api/render?" + paramTry(), { method: "POST" });
    tampilHasilTry(await r.blob(), r.headers);
  } catch (e) { notis("#notis-try", e.message, "galat"); }
}
async function kirimFoto(file) {
  stopKamera();
  notis("#notis-try", "Mencari badan di foto…");
  const fd = new FormData(); fd.append("file", file);
  try {
    const r = await api("/api/foto?" + paramTry(), { method: "POST", body: fd });
    st.t.foto = true;
    tampilHasilTry(await r.blob(), r.headers);
  } catch (e) { notis("#notis-try", e.message, "galat"); }
}
$("#btn-foto").onclick = () => $("#in-foto").click();
$("#try-kosong").onclick = () => { if (st.kain.length) $("#in-foto").click(); else if (st.model === "siap") $("#in-kain").click(); else tampil("deteksi"); };
$("#in-foto").onchange = e => { const f = e.target.files[0]; e.target.value = ""; if (f) kirimFoto(f); };

$("#btn-kain").onclick = () => $("#in-kain").click();
$("#in-kain").onchange = async e => {
  const fs = [...e.target.files].slice(0, 5); e.target.value = "";
  if (!fs.length) return;
  const fd = new FormData(); fs.forEach(f => fd.append("file", f));
  notis("#notis-try", "Membaca kain…");
  try {
    const j = await (await api("/api/kain", { method: "POST", body: fd })).json();
    st.kain = j.kain; st.t.utama = 0; st.t.bergilir = j.kain.length > 1;
    $$("input[name=gilir]").forEach(r => r.checked = r.value === (st.t.bergilir ? "1" : "0"));
    segarkanTry(); notis("#notis-try", j.catatan || "Kain baru terpasang.", "ok");
    if (st.t.foto) renderFoto();
  } catch (err) { notis("#notis-try", err.message, "galat"); }
};
$("#btn-padan").onclick = () => $("#in-padan").click();
$("#in-padan").onchange = async e => {
  const f = e.target.files[0]; e.target.value = ""; if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  try {
    await api("/api/padanan", { method: "POST", body: fd });
    st.t.gabung = true; $$("input[name=gabung]").forEach(r => r.checked = r.value === "1");
    notis("#notis-try", "Kain padanan terpasang di lengan dan pinggiran bawah.", "ok"); jadwalRender();
  } catch (err) { notis("#notis-try", err.message, "galat"); }
};

$("#btn-kam2").onclick = async () => {
  if (st.cam.on && st.cam.mode === "tryon") { stopKamera(); notis("#notis-try", ""); return; }
  if (!(await nyalakanKamera("tryon"))) return;
  $("#try-kosong").hidden = true; $("#try-kanvas").hidden = false;
  st.t.foto = false; fetch("/api/foto/hapus", { method: "POST" });
  notis("#notis-try", "Kamera menyala. Mundur sampai bahu terlihat.");
  loopTry(st.cam.token);
};
async function loopTry(tok) {
  let pertama = true;
  while (st.cam.on && st.cam.token === tok) {
    try {
      const b = await ambilFrame(512, 0.8);
      if (!b) { await tidur(80); continue; }
      const r = await fetch("/api/frame?" + paramTry(pertama ? { baru: 1 } : {}), { method: "POST", body: b });
      pertama = false;
      if (st.cam.token !== tok) break;
      if (!r.ok) { const j = await r.json().catch(() => ({})); notis("#notis-try", j.galat || "Kesalahan server.", "galat"); await tidur(800); continue; }
      tampilHasilTry(await r.blob(), r.headers);
    } catch { await tidur(500); }
  }
}
$("#btn-simpan").onclick = () => {
  if (!st.t.hasil) { notis("#notis-try", "Belum ada hasil untuk disimpan. Pilih foto atau nyalakan kamera dulu."); return; }
  const a = document.createElement("a"); a.href = "/api/hasil.png?t=" + Date.now(); a.download = "coba_kemeja_batik.png";
  document.body.appendChild(a); a.click(); a.remove();
  notis("#notis-try", "Hasil tersimpan.", "ok");
};

/* ---------- pengaturan baju ---------- */
$$("input[name=badan]").forEach(r => r.onchange = () => {
  st.t.badan = r.value;
  st.t.gabung = r.value === "wanita";                    // wanita biasanya motif gabungan, pria satu motif (bisa diubah)
  $$("input[name=gabung]").forEach(x => x.checked = x.value === (st.t.gabung ? "1" : "0"));
  jadwalRender();
});
$$("input[name=lengan]").forEach(r => r.onchange = () => { st.t.lengan = r.value; jadwalRender(); });
$$("input[name=gabung]").forEach(r => r.onchange = () => { st.t.gabung = r.value === "1"; jadwalRender(); });
$$("input[name=maks]").forEach(r => r.onchange = () => { st.t.maks = +r.value; jadwalRender(); });
$$("input[name=gilir]").forEach(r => r.onchange = () => { st.t.bergilir = r.value === "1"; jadwalRender(); });
$("#skala").oninput = e => { st.t.skala = +e.target.value; $("#skala-out").textContent = Math.round(st.t.skala * 100) + "%"; jadwalRender(); };

window.addEventListener("beforeunload", stopKamera);
cekStatus();
aturTombol();
