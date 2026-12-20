# Mocap: dari file mocap gratis (disarankan) atau dari video

Gerakan dari file mocap (`import_mocap.py`) atau rekaman HP (`video2clip.py`) dijadikan animasi fighter. Alurnya:
file mocap / video → posisi sendi → pose keys `rig_pipeline/moves.py` → bake dengan `reanim.py`.
Proporsi tiap fighter, IK, dan kaki napak di lantai diurus `rig.solve`, jadi satu rekaman bisa dipakai semua karakter.

## Dari file mocap (BVH / FBX), kualitas paling bagus

Sumber gratis dengan lisensi yang jelas:
- **CMU Motion Capture Database** (BVH, bebas dipakai untuk proyek apa pun): https://github.com/meshula/cmu-mocap.
  Indeks gerakan ada di `cmu-mocap-index-text.txt`. Yang cocok untuk bertarung: `14_01`–`14_03`, `13_17`, `13_18` (boxing), `86_01` (tendangan + pukulan), `74_03`–`74_06` (kick), `111_19`, `113_13`.
- **Mixamo** (FBX, gratis dengan akun Adobe): pilih gerakannya, Download, Format FBX, **Without Skin**, 30 fps.

```
python import_mocap.py 14_01.bvh --scan
python import_mocap.py 14_01.bvh light1 --start 31.41 --end 31.80 --who Jacob
cd ../rig_pipeline && python reanim.py ../../09_Rigged_Characters Jacob
```

- `--scan` menampilkan semua pukulan/tendangan di take panjang: waktunya, tangan/kaki mana, jenisnya (straight/hook/uppercut/kick), lead/rear, dan seberapa keras.
  Potong dengan `--start` sekitar 0.12 s sebelum kontak (jab) sampai 0.4 s sebelum kontak (heavy), dan `--end` setelah tangan kembali ke guard.
  Jangan sampai potongan ikut pukulan berikutnya.
- Yang diurus otomatis:
  - **mirror ke kaki depan fighter** (rekaman southpaw → fighter orthodox, dan sebaliknya)
  - **arah ke lawan** dari arah pukulan, bukan dari pinggul
  - **footprint**: kuda-kuda rekaman diskalakan ke kuda-kuda fighter, kaki yang napak tetap diam
  - **foot lock**: kaki yang menapak dikunci, tidak ngepel lantai
  - **blend** awal/akhir ke stance fighter (`--blend 0.12 0.22`); tangan mengayun memutari bahu, tidak menembus badan
  - **frame kontak** pindah ke saat kepalan/kaki benar-benar mendarat; damage dan reaksi tetap dari gerakan lama
  - **timing tetap**: kalau recovery rekaman lebih cepat dari gerakan lama, recovery diperlambat (maks 1.5x) supaya balance tidak berubah
- `reanim.py` hanya mengganti animasi di GLB yang sudah ada (mesh dan editan manual aman). Pakai `build.py` hanya untuk fighter baru.

## Dari video (sekali saja)

```
pip install mediapipe opencv-python numpy
curl -L -o models/pose_landmarker_heavy.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
```

## Cara merekam (paling menentukan hasil)

- **Kamera diam**: pakai tripod atau taruh di rak, setinggi pinggang, jarak 3–4 m. Jangan di-zoom dan jangan digerakkan.
- **Seluruh badan masuk frame** dari kepala sampai telapak kaki, sepanjang gerakan (termasuk waktu nendang atau loncat).
- **Satu orang saja** di frame.
- **Baju kontras** dengan latar dan badan. Jaket hitam di depan baju hitam bikin lengan susah kebaca, terutama waktu tangan di depan muka.
- **Sudut 3/4 depan** (sekitar 30–45° dari depan) paling bagus. Dari samping persis, lengan yang jauh ketutup badan.
- 30 atau 60 fps, cahaya terang dan rata.
- Mulai dan akhiri gerakan di **stance bertarung**, biar nyambung mulus ke idle di game.
- Satu gerakan per potongan. Kalau satu video isinya banyak gerakan, potong pakai `--start`/`--end`.

## Pakai

```
python video2clip.py rekaman.mp4 heavy --start 1.2 --end 2.3 --preview
```

(Bake: lihat `reanim.py` di atas.)

- `NAME` = nama clip. Kalau namanya **sudah ada** (`light1`, `heavy`, `skill`, `taunt`, `gSuplex`, ...), gerakannya diganti rekaman,
  tapi hit frame dan cancel time bawaan tetap dipakai. Kalau timing kontaknya beda, kasih `--hits`.
- `--hits "0.32:12:head:punch"` = waktu kontak (detik dari awal clip) : damage : reaksi (`head` `headL` `body` `low` `up` `stagger` `knockdown` `launch`) : efek (`punch` `kick` `heavy`).
  Bisa lebih dari satu, dipisah koma.
- `--preview` = bikin `clips/NAME_preview.mp4` dengan tulang tergambar. **Selalu cek ini dulu**: kalau tulangnya meleset di video, di game juga bakal meleset.
- `--mirror` = tukar kiri dan kanan.
- `--loop` = untuk idle/stance yang berulang (ujung klip di-blend ke awal).
- `--who Kristin,Jini` = hanya fighter tertentu yang pakai clip ini.
- `--grip 0..1` = kepalan tangan (1 = mengepal). MediaPipe tidak membaca jari.
- `--smooth 1.2` = penghalusan jitter (frame). Naikkan kalau gerakan bergetar, turunkan kalau pukulan jadi lembek.

Hasilnya masuk ke `clips/NAME.json`. Clip di subfolder `clips/_off/` **tidak** dibaca (disimpan saja): `light1`/`light2`/`heavy` Jacob
dipindah ke sana karena sekarang semua fighter pakai basic attack yang sama (`basics()` di `rig_pipeline/moves.py`).
Bake ulang fighter yang mau dites:

```
cd ../rig_pipeline
python reanim.py ../../09_Rigged_Characters Kristin
```
(Jangan pakai `build.py` untuk fighter yang sudah ada: itu menulis ulang mesh dan menghapus editan manual, seperti leher Jini.)

## Batasan

- **Jari dan putaran pergelangan** tidak terbaca. Dipakai nilai default (`lt/rt`, `lw/rw`, `--grip`).
- **Grapple dua orang** (suplex dan sejenisnya) di game adalah pasangan clip penyerang + korban yang disinkronkan.
  Rekaman satu orang hanya mengganti sisi penyerang; clip korban (`v_...`) tetap yang lama, jadi cek posisi tangannya.
- **Gerak maju/mundur menjauhi kamera** diperkirakan dari ukuran badan di gambar, jadi kurang akurat. Gerak ke kiri/kanan frame lebih akurat.
- Hasil uji (karakter game dirender jadi video, lalu dibandingkan dengan pose aslinya): badan dan kaki meleset 6–16°,
  lengan 22–47° waktu tangan menutupi muka dengan baju gelap. Konversinya sendiri cuma menyumbang ~7°.
  Sebagian besar error datang dari deteksi pose, jadi kualitas rekaman yang paling menentukan.
