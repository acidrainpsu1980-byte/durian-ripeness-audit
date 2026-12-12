# Round-5 frozen embeddings used by Supplementary Table S39b (B5b)

Copied unchanged from the GPU host (`/root/durian_r5/emb`); md5 sums in `docs/round5/emb_md5_list.txt`; extraction described in
`docs/round5/README_embeddings.md`. One row per deposited capture file (thermal 2,174; multispectral 2,348, with 8 band embeddings each;
RGB 2,718) or per recording (sound, 538; the probes use the 432 analysed ones). All arrays are float32 with 768 dimensions per embedding.
The index files give the file name (`file`) or recording key (`key`) of each row.

| File | Encoder and feature | Index |
|---|---|---|
| `thermal_dinov2_padsq_fixed20to40C_pooler.npy` | DINOv2-base, pooler output; thermal frame padded to a square, fixed 20-40 degC scale | `thermal_dinov2_padsq_fixed20to40C_index.parquet` |
| `multispectral_dinov2_band8_pooler.npy` | DINOv2-base, pooler output of each of the eight bands | `multispectral_dinov2_band8_index.parquet` |
| `rgb_dinov2_padsq_pooler.npy` | DINOv2-base, pooler output; RGB crop padded to a square | `rgb_dinov2_padsq_index.parquet` |
| `audio_beats_W150_maskedmean_recording.npy` | BEATs, 150 ms knock windows, masked mean, averaged over the knocks of a recording | `audio_beats_W150_recording_index.parquet` |

Use: `R5_EMB=intermediate_r5emb bash src/revision1b/run_b5_b7.sh` (repo root). The other round-5 embeddings (secondary encoders, 2.3 GB in total)
are not shipped.
