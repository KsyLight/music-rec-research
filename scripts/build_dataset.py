import json
import os
import duckdb

OUT_DIR = "data/processed"
os.makedirs(OUT_DIR, exist_ok=True)

WINDOW_START = "2008-05-01 00:00:00"
WINDOW_END = "2009-05-01 00:00:00"
MIN_TRAIN_LISTENERS = 5

con = duckdb.connect()

print("1. Loading 12-month slice (2008-05-01 .. 2009-04-30) and deduplicating...", flush=True)
con.execute(f"""
CREATE TEMP TABLE raw_slice AS
SELECT DISTINCT
    user_id,
    CAST(timestamp AS TIMESTAMP) AS timestamp_utc,
    NULLIF(TRIM(musicbrainz_track_id), '') AS recording_mbid,
    NULLIF(TRIM(musicbrainz_artist_id), '') AS artist_mbid,
    TRIM(artist_name) AS artist_name,
    TRIM(track_name) AS track_name,
    COALESCE(
        NULLIF(TRIM(musicbrainz_track_id), ''),
        LOWER(TRIM(artist_name)) || ' ||| ' || LOWER(TRIM(track_name))
    ) AS track_id
FROM read_parquet('data/raw/lastfm1k/*.parquet')
WHERE timestamp >= TIMESTAMP '{WINDOW_START}'
  AND timestamp < TIMESTAMP '{WINDOW_END}'
  AND artist_name IS NOT NULL AND TRIM(artist_name) != ''
  AND track_name IS NOT NULL AND TRIM(track_name) != ''
""")

raw_count, raw_users, raw_tracks = con.execute("""
SELECT COUNT(*), COUNT(DISTINCT user_id), COUNT(DISTINCT track_id) FROM raw_slice
""").fetchone()
print(f"   Raw 12m slice (deduped): {raw_count:,} events | {raw_users:,} users | {raw_tracks:,} unique tracks", flush=True)

# 2. Global chronological split 70% / 15% / 15%
val_start, test_start = con.execute("""
SELECT
    quantile_disc(timestamp_utc, 0.70) AS val_start,
    quantile_disc(timestamp_utc, 0.85) AS test_start
FROM raw_slice
""").fetchone()
print(f"2. Chronological split boundaries: val_start={val_start}, test_start={test_start}", flush=True)

con.execute(f"""
CREATE TEMP TABLE split_slice AS
SELECT
    *,
    CASE
        WHEN timestamp_utc < TIMESTAMP '{val_start}' THEN 'train'
        WHEN timestamp_utc < TIMESTAMP '{test_start}' THEN 'val'
        ELSE 'test'
    END AS split
FROM raw_slice
""")

# 3. Fixed catalog built strictly from train period (>= MIN_TRAIN_LISTENERS unique users)
print(f"3. Building fixed catalog from train period (min_listeners >= {MIN_TRAIN_LISTENERS})...", flush=True)
con.execute(f"""
CREATE TEMP TABLE catalog_base AS
SELECT
    ROW_NUMBER() OVER (ORDER BY COUNT(DISTINCT user_id) DESC, COUNT(*) DESC, track_id)::INT32 AS track_idx,
    track_id,
    ANY_VALUE(recording_mbid) AS recording_mbid,
    MODE(artist_mbid) AS artist_mbid,
    MODE(artist_name) AS artist_name,
    MODE(track_name) AS track_name,
    COUNT(*)::INT32 AS train_plays,
    COUNT(DISTINCT user_id)::INT32 AS train_listeners
FROM split_slice
WHERE split = 'train'
GROUP BY track_id
HAVING COUNT(DISTINCT user_id) >= {MIN_TRAIN_LISTENERS}
""")

cat_size, cat_with_mbid = con.execute("""
SELECT COUNT(*), COUNT(recording_mbid) FROM catalog_base
""").fetchone()
print(f"   Fixed catalog: {cat_size:,} tracks ({cat_with_mbid:,} with recording_mbid, {cat_with_mbid / cat_size * 100:.1f}%)", flush=True)

# 4. Filter events to fixed catalog (normalized fact table using integer track_idx)
con.execute("""
CREATE TEMP TABLE filtered_listens AS
SELECT
    s.user_id,
    s.timestamp_utc,
    c.track_idx,
    s.split
FROM split_slice s
INNER JOIN catalog_base c ON s.track_id = c.track_id
ORDER BY s.timestamp_utc, s.user_id
""")

filt_count, filt_users = con.execute("""
SELECT COUNT(*), COUNT(DISTINCT user_id) FROM filtered_listens
""").fetchone()
print(f"   Filtered listens: {filt_count:,} events ({filt_count / raw_count * 100:.1f}% retained) | {filt_users:,} users", flush=True)

# 5. Build artist-level genre/tag lookup from ListenBrainz metadata_spark (for fallback when recording_mbid isn't in sample)
print("4. Enriching catalog with ListenBrainz/MusicBrainz metadata...", flush=True)
con.execute("""
CREATE TEMP TABLE lb_rec_genres AS
SELECT
    recording_mbid,
    LIST(genre ORDER BY total_cnt DESC)[1:8] AS genres
FROM (
    SELECT recording_mbid, LOWER(TRIM(genre)) AS genre, SUM(cnt) AS total_cnt
    FROM (
        SELECT recording_mbid, genre, genre_count AS cnt FROM read_parquet('data/raw/metadata_spark/recording_genre.parquet')
        UNION ALL
        SELECT recording_mbid, genre, genre_count AS cnt FROM read_parquet('data/raw/metadata_spark/release_group_genre.parquet')
        UNION ALL
        SELECT recording_mbid, genre, genre_count AS cnt FROM read_parquet('data/raw/metadata_spark/artist_genre.parquet')
    )
    WHERE genre IS NOT NULL AND TRIM(genre) != ''
    GROUP BY recording_mbid, LOWER(TRIM(genre))
)
GROUP BY recording_mbid
""")

con.execute("""
CREATE TEMP TABLE lb_rec_tags AS
SELECT
    recording_mbid,
    LIST(tag ORDER BY total_cnt DESC)[1:12] AS tags
FROM (
    SELECT recording_mbid, LOWER(TRIM(tag)) AS tag, SUM(cnt) AS total_cnt
    FROM (
        SELECT recording_mbid, tag, tag_count AS cnt FROM read_parquet('data/raw/metadata_spark/recording_tag.parquet')
        UNION ALL
        SELECT recording_mbid, tag, tag_count AS cnt FROM read_parquet('data/raw/metadata_spark/release_group_tag.parquet')
        UNION ALL
        SELECT recording_mbid, tag, tag_count AS cnt FROM read_parquet('data/raw/metadata_spark/artist_tag.parquet')
    )
    WHERE tag IS NOT NULL AND TRIM(tag) != ''
    GROUP BY recording_mbid, LOWER(TRIM(tag))
)
GROUP BY recording_mbid
""")

# Artist-level fallback: map artist_mbid -> top genres / tags via recording_artist.parquet
con.execute("""
CREATE TEMP TABLE lb_artist_map AS
SELECT DISTINCT
    UNNEST(artist_mbids) AS artist_mbid,
    recording_mbid
FROM read_parquet('data/raw/metadata_spark/recording_artist.parquet')
WHERE artist_mbids IS NOT NULL
""")

con.execute("""
CREATE TEMP TABLE lb_artist_genres AS
SELECT
    artist_mbid,
    LIST(genre ORDER BY total_cnt DESC)[1:8] AS genres
FROM (
    SELECT m.artist_mbid, LOWER(TRIM(g.genre)) AS genre, SUM(g.genre_count) AS total_cnt
    FROM lb_artist_map m
    JOIN read_parquet('data/raw/metadata_spark/artist_genre.parquet') g
      ON m.recording_mbid = g.recording_mbid
    WHERE g.genre IS NOT NULL AND TRIM(g.genre) != ''
    GROUP BY m.artist_mbid, LOWER(TRIM(g.genre))
)
GROUP BY artist_mbid
""")

con.execute("""
CREATE TEMP TABLE lb_artist_tags AS
SELECT
    artist_mbid,
    LIST(tag ORDER BY total_cnt DESC)[1:12] AS tags
FROM (
    SELECT m.artist_mbid, LOWER(TRIM(t.tag)) AS tag, SUM(t.tag_count) AS total_cnt
    FROM lb_artist_map m
    JOIN read_parquet('data/raw/metadata_spark/artist_tag.parquet') t
      ON m.recording_mbid = t.recording_mbid
    WHERE t.tag IS NOT NULL AND TRIM(t.tag) != ''
    GROUP BY m.artist_mbid, LOWER(TRIM(t.tag))
)
GROUP BY artist_mbid
""")

con.execute("""
CREATE TEMP TABLE lb_rec_len AS
SELECT
    recording_mbid,
    MEDIAN(length)::BIGINT AS length_ms
FROM read_parquet('data/raw/metadata_spark/recording_length.parquet')
WHERE length IS NOT NULL AND length > 0
GROUP BY recording_mbid
""")

con.execute("""
CREATE TEMP TABLE lb_artist_country AS
SELECT
    artist_mbid,
    ANY_VALUE(country_code) AS country_code
FROM read_parquet('data/raw/metadata_spark/artist_country_code.parquet')
GROUP BY artist_mbid
""")

con.execute("""
CREATE TEMP TABLE catalog_enriched AS
SELECT
    c.track_idx,
    c.track_id,
    c.recording_mbid,
    c.artist_mbid,
    c.artist_name,
    c.track_name,
    c.train_plays,
    c.train_listeners,
    l.length_ms,
    ac.country_code AS artist_country,
    COALESCE(rg.genres, ag.genres, []) AS genres,
    COALESCE(rt.tags, atg.tags, []) AS tags,
    CASE
        WHEN rg.genres IS NOT NULL OR rt.tags IS NOT NULL THEN 'recording_mbid'
        WHEN ag.genres IS NOT NULL OR atg.tags IS NOT NULL THEN 'artist_mbid'
        ELSE 'none'
    END AS metadata_match_level
FROM catalog_base c
LEFT JOIN lb_rec_genres rg ON c.recording_mbid = rg.recording_mbid
LEFT JOIN lb_rec_tags rt ON c.recording_mbid = rt.recording_mbid
LEFT JOIN lb_artist_genres ag ON c.artist_mbid = ag.artist_mbid
LEFT JOIN lb_artist_tags atg ON c.artist_mbid = atg.artist_mbid
LEFT JOIN lb_rec_len l ON c.recording_mbid = l.recording_mbid
LEFT JOIN lb_artist_country ac ON c.artist_mbid = ac.artist_mbid
ORDER BY c.track_idx
""")

# 5. Export Parquet with ZSTD compression
listens_path = os.path.join(OUT_DIR, "listens.parquet")
catalog_path = os.path.join(OUT_DIR, "catalog_metadata.parquet")

con.execute(f"COPY filtered_listens TO '{listens_path}' (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 9)")
con.execute(f"COPY catalog_enriched TO '{catalog_path}' (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 9)")

# 6. Gather detailed statistics
split_stats = con.execute("""
SELECT split, COUNT(*) AS events, COUNT(DISTINCT user_id) AS users, COUNT(DISTINCT track_idx) AS tracks,
       MIN(timestamp_utc) AS min_ts, MAX(timestamp_utc) AS max_ts
FROM filtered_listens
GROUP BY split
ORDER BY min_ts
""").fetchall()

meta_stats = con.execute("""
SELECT metadata_match_level, COUNT(*) AS tracks,
       SUM(CASE WHEN len(genres) > 0 THEN 1 ELSE 0 END) AS with_genres,
       SUM(CASE WHEN len(tags) > 0 THEN 1 ELSE 0 END) AS with_tags
FROM catalog_enriched
GROUP BY metadata_match_level
""").fetchall()

# Discovery test evaluation stats (users with history in train+val and >=1 NEW track in test)
eval_stats = con.execute("""
WITH hist AS (
    SELECT user_id, track_idx
    FROM filtered_listens
    WHERE split IN ('train', 'val')
    GROUP BY user_id, track_idx
),
hist_cnt AS (
    SELECT user_id, COUNT(*) AS hist_unique_tracks
    FROM hist
    GROUP BY user_id
),
test_new AS (
    SELECT f.user_id, f.track_idx
    FROM filtered_listens f
    LEFT JOIN hist h ON f.user_id = h.user_id AND f.track_idx = h.track_idx
    WHERE f.split = 'test' AND h.track_idx IS NULL
    GROUP BY f.user_id, f.track_idx
),
test_user_cnt AS (
    SELECT t.user_id, hc.hist_unique_tracks, COUNT(*) AS new_test_tracks
    FROM test_new t
    INNER JOIN hist_cnt hc ON t.user_id = hc.user_id
    GROUP BY t.user_id, hc.hist_unique_tracks
)
SELECT
    COUNT(*) AS eligible_test_users,
    SUM(CASE WHEN hist_unique_tracks <= 5 THEN 1 ELSE 0 END) AS cold_start_le5_users,
    CAST(quantile_cont(hist_unique_tracks, 0.20) AS INTEGER) AS hist_p20,
    CAST(MEDIAN(hist_unique_tracks) AS INTEGER) AS hist_median,
    CAST(MEDIAN(new_test_tracks) AS INTEGER) AS new_test_tracks_median,
    SUM(new_test_tracks) AS total_new_test_pairs
FROM test_user_cnt
""").fetchone()

long_tail_tracks = con.execute("""
SELECT COUNT(*) FROM catalog_enriched WHERE train_listeners <= 10
""").fetchone()[0]

listens_mb = os.path.getsize(listens_path) / (1024 * 1024)
catalog_mb = os.path.getsize(catalog_path) / (1024 * 1024)

stats = {
    "window": {"start": WINDOW_START, "end": WINDOW_END},
    "min_train_listeners": MIN_TRAIN_LISTENERS,
    "raw_12m_deduped": {"events": raw_count, "users": raw_users, "unique_tracks": raw_tracks},
    "filtered_dataset": {
        "events": filt_count,
        "events_retained_pct": round(filt_count / raw_count * 100, 2),
        "users": filt_users,
        "catalog_tracks": cat_size,
        "catalog_with_recording_mbid": cat_with_mbid,
        "catalog_with_recording_mbid_pct": round(cat_with_mbid / cat_size * 100, 2),
        "catalog_long_tail_le10_listeners": long_tail_tracks,
    },
    "splits": [
        {
            "split": r[0],
            "events": r[1],
            "users": r[2],
            "tracks": r[3],
            "min_ts": str(r[4]),
            "max_ts": str(r[5]),
        }
        for r in split_stats
    ],
    "metadata_coverage": [
        {"match_level": r[0], "tracks": r[1], "with_genres": r[2], "with_tags": r[3]}
        for r in meta_stats
    ],
    "test_discovery_eval": {
        "eligible_users": eval_stats[0],
        "cold_start_le5_users": eval_stats[1],
        "history_p20_unique_tracks": eval_stats[2],
        "history_median_unique_tracks": eval_stats[3],
        "new_test_tracks_median": eval_stats[4],
        "total_new_test_pairs": eval_stats[5],
    },
    "file_sizes_mb": {
        "listens_parquet": round(listens_mb, 2),
        "catalog_metadata_parquet": round(catalog_mb, 2),
        "total_mb": round(listens_mb + catalog_mb, 2),
    },
}

with open(os.path.join(OUT_DIR, "dataset_stats.json"), "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)

print("\n=== DONE! Summary ===")
print(json.dumps(stats, indent=2, ensure_ascii=False))
