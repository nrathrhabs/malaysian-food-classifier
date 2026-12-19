# Data

This folder describes the dataset for the Malaysian food classifier. The images themselves are **not** stored in Git (see `.gitignore`); only this file and `sources.csv` are.

## Classes (locked)

12 classes. The folder name is the class name.

| # | Folder | Notes |
| --- | --- | --- |
| 1 | `nasi_lemak` | Many variations of sides |
| 2 | `roti_canai` | Similar to roti telur and murtabak |
| 3 | `satay` | Skewers look alike across meats |
| 4 | `char_kuey_teow` | Close to mee goreng |
| 5 | `mee_goreng` | Close to char kuey teow |
| 6 | `curry_laksa` | Curry laksa only. Assam laksa is not covered in v1 |
| 7 | `cendol` | Close to ais kacang |
| 8 | `ais_kacang` | Close to cendol |
| 9 | `apam_balik` | Folded vs open look |
| 10 | `nasi_goreng` | Close to other fried rice varieties |
| 11 | `rendang` | Beef vs chicken colour similarity |
| 12 | `teh_tarik` | Cups and drinks look alike |

**Laksa decision:** the model learns curry laksa only (orange coconut-milk broth, tofu puffs, thick noodles). Assam laksa has a very different look (thin tamarind broth, mackerel, pineapple, mint), so it is out of scope for version 1 rather than mixed in.

## Layout

```
data/raw/<class_name>/<filename>.jpg
```

## File naming rule

```
<class>_<session>_<n>.jpg      e.g. nasi_lemak_s014_003.jpg
```

- `class` is the folder name (it contains underscores, so read the name from the right).
- `session` is `s` plus 3 digits. One session is one plate or one sitting; every photo of that plate shares it. Each openly licensed image gets its own session.
- `n` is a 3-digit counter within the session.
- Why: the train, validation and test split is grouped by session, so near-identical photos never end up on both sides of the split.

## sources.csv

One row per image.

| Column | Meaning |
| --- | --- |
| filename | Matches the file in `data/raw/<class>/` |
| class | Class folder name |
| session_id | e.g. `s014` |
| source | `own_photo`, `wikimedia`, `kaggle`, ... |
| author | Photographer or uploader |
| licence | `own_work`, `CC BY-SA 4.0`, ... |
| url | Source link for external images; empty for own photos |
| date_taken | `YYYY-MM-DD` |
| consent | `n/a` for own photos; `yes` when a friend or family member contributed photos with permission |

## Rules

- Use only photos you took yourself, photos contributed with permission, or images whose licence allows reuse. Follow attribution terms.
- Do not scrape Google Images, Instagram or food blogs.
- Avoid faces. One dish per photo.
- Never commit raw images.

## Counts

Update weekly.

| Class | Images | Sessions |
| --- | --- | --- |
| nasi_lemak | 0 | 0 |
| roti_canai | 0 | 0 |
| satay | 0 | 0 |
| char_kuey_teow | 0 | 0 |
| mee_goreng | 0 | 0 |
| curry_laksa | 0 | 0 |
| cendol | 0 | 0 |
| ais_kacang | 0 | 0 |
| apam_balik | 0 | 0 |
| nasi_goreng | 0 | 0 |
| rendang | 0 | 0 |
| teh_tarik | 0 | 0 |
