# netflix_analysis_notebook.py
# Paste into a Jupyter cell and run.
# Requirements: pandas, numpy, matplotlib

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import calendar
from matplotlib.ticker import MaxNLocator

# -------------------------
# Settings / paths
# -------------------------
DATA_PATH = "data/netflix_titles.csv"   # change if needed
OUT_DIR = "outputs"
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# -------------------------
# Utility functions
# -------------------------
def save_fig(fig, name, dpi=150):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, bbox_inches='tight', dpi=dpi)
    print(f"Saved: {path}")

def explode_col(df_in, colname, new_col=None):
    """Explode comma-separated column into rows. Returns a copy."""
    new_col = new_col or colname
    s = df_in[colname].fillna('')
    lists = s.str.split(r',\s*')
    lists = lists.apply(lambda lst: [] if lst == [''] else lst)
    df2 = df_in.copy()
    df2[new_col] = lists
    return df2.explode(new_col).reset_index(drop=True)

def clean_strcol(s):
    if pd.isna(s):
        return pd.NA
    return str(s).strip()

# -------------------------
# 1. Load dataset
# -------------------------
df = pd.read_csv(DATA_PATH)
print("Initial rows:", len(df))
display(df.head(3))

# -------------------------
# 2. Basic cleaning & types
# -------------------------
# Normalize string columns
str_cols = ['type','title','director','cast','country','rating','duration','listed_in','description']
for c in str_cols:
    if c in df.columns:
        df[c] = df[c].replace({np.nan: None}).apply(lambda x: x.strip() if isinstance(x, str) else None)

# Date conversions
if 'date_added' in df.columns:
    df['date_added'] = pd.to_datetime(df['date_added'], errors='coerce')

if 'release_year' in df.columns:
    df['release_year'] = pd.to_numeric(df['release_year'], errors='coerce').astype('Int64')

# -------------------------
# 3. Parse duration
# -------------------------
df['duration_num'] = pd.to_numeric(df['duration'].str.extract(r'(\d+)')[0], errors='coerce')
df['duration_min'] = np.where(df['type'].str.lower() == 'movie', df['duration_num'], np.nan)
df['seasons'] = np.where(df['type'].str.lower() == 'tv show', df['duration_num'], np.nan)

# -------------------------
# 4. Derived cols
# -------------------------
df['added_year'] = df['date_added'].dt.year
df['added_month'] = df['date_added'].dt.month
df['added_month_name'] = df['date_added'].dt.month_name()

# Standardize blanks -> NaN
for c in ['director','cast','country','rating','listed_in']:
    if c in df.columns:
        df[c] = df[c].replace({None: pd.NA, '': pd.NA})

# -------------------------
# 5. Exploded helper frames
# -------------------------
df_genre = explode_col(df, 'listed_in', 'genre').loc[lambda d: d['genre'].notna()]
df_country = explode_col(df, 'country', 'country_exploded').loc[lambda d: d['country_exploded'].notna()]
df_cast = explode_col(df, 'cast', 'actor').loc[lambda d: d['actor'].notna()]
df_director = explode_col(df, 'director', 'director_exploded').loc[lambda d: d['director_exploded'].notna()]

# strip whitespace in exploded columns
for col in ['genre','country_exploded','actor','director_exploded']:
    if col in df_genre.columns:
        df_genre[col] = df_genre[col].str.strip()
    if col in df_country.columns:
        df_country[col] = df_country[col].str.strip()
    if col in df_cast.columns:
        df_cast[col] = df_cast[col].str.strip()
    if col in df_director.columns:
        df_director[col] = df_director[col].str.strip()

# -------------------------
# 6. Analysis & Plots
# Each plot is saved to outputs/figures/
# -------------------------
# 6.1 Movies vs TV Shows
type_counts = df['type'].value_counts(dropna=True)
fig, ax = plt.subplots(figsize=(6,4))
type_counts.plot(kind='bar', ax=ax)
ax.set_title('Count: Movies vs TV Shows')
ax.set_xlabel('Type')
ax.set_ylabel('Count')
ax.yaxis.set_major_locator(MaxNLocator(integer=True))
plt.tight_layout()
save_fig(fig, "movies_vs_tvshows.png")
plt.show()

# 6.2 Top genres globally (top 20)
top_genres = df_genre['genre'].value_counts().head(20)
fig, ax = plt.subplots(figsize=(8,6))
top_genres.sort_values().plot(kind='barh', ax=ax)
ax.set_title('Top 20 Genres (By Title Count)')
ax.set_xlabel('Number of Titles')
plt.tight_layout()
save_fig(fig, "top20_genres.png")
plt.show()

# 6.3 Release years distribution (release_year)
release_counts = df['release_year'].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(10,4))
# remove NaN index if present
valid_release = release_counts[release_counts.index.notna()]
valid_release.plot(kind='line', marker='o', ax=ax)
ax.set_title('Number of Titles by Release Year')
ax.set_xlabel('Release Year')
ax.set_ylabel('Number of Titles')
plt.tight_layout()
save_fig(fig, "titles_by_release_year.png")
plt.show()

# 6.4 Top countries producing content (top 20)
country_counts = df_country['country_exploded'].value_counts().head(20)
fig, ax = plt.subplots(figsize=(8,6))
country_counts.sort_values().plot(kind='barh', ax=ax)
ax.set_title('Top 20 Countries by Title Count')
ax.set_xlabel('Number of Titles')
plt.tight_layout()
save_fig(fig, "top20_countries.png")
plt.show()

# 6.5 Trend of content added year-by-year (date_added)
added_year_count = df['added_year'].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(10,4))
added_year_count.plot(kind='bar', ax=ax)
ax.set_title('Titles Added to Netflix by Year (based on date_added)')
ax.set_xlabel('Year Added')
ax.set_ylabel('Number of Titles Added')
plt.tight_layout()
save_fig(fig, "titles_added_by_year.png")
plt.show()

# -------------------------
# 7. Demographics & targeting
# -------------------------
# 7.1 Rating distribution
rating_counts = df['rating'].fillna('Unknown').value_counts()
fig, ax = plt.subplots(figsize=(8,5))
rating_counts.head(15).plot(kind='bar', ax=ax)
ax.set_title('Top Ratings by Title Count')
ax.set_xlabel('Rating')
ax.set_ylabel('Count')
plt.tight_layout()
save_fig(fig, "rating_distribution.png")
plt.show()

# 7.2 Countries producing TV-MA (proportion)
if 'rating' in df.columns:
    df_tvma = df[df['rating'] == 'TV-MA']
    df_tvma_country = explode_col(df_tvma, 'country', 'country_exploded').loc[lambda d: d['country_exploded'].notna()]
    tvma_counts = df_tvma_country['country_exploded'].value_counts()
    total_counts = df_country['country_exploded'].value_counts()
    tvma_prop = (tvma_counts / total_counts).dropna().sort_values(ascending=False).head(20)
    if not tvma_prop.empty:
        fig, ax = plt.subplots(figsize=(8,6))
        tvma_prop.sort_values().plot(kind='barh', ax=ax)
        ax.set_title('Top Countries by Proportion of TV-MA Titles')
        ax.set_xlabel('Proportion (TV-MA / Total Titles)')
        plt.tight_layout()
        save_fig(fig, "tvma_by_country_prop.png")
        plt.show()

# 7.3 Genres associated with Movies vs TV Shows
df_gen_full = explode_col(df, 'listed_in', 'genre').loc[lambda d: d['genre'].notna()]
type_gen = pd.crosstab(df_gen_full['genre'], df_gen_full['type'])
top_genres_index = type_gen.sum(axis=1).sort_values(ascending=False).head(20).index
fig, ax = plt.subplots(figsize=(10,6))
type_gen.loc[top_genres_index].plot(kind='bar', ax=ax)
ax.set_title('Genre counts by Type (Movie vs TV Show) — Top 20 Genres')
ax.set_xlabel('Genre')
ax.set_ylabel('Counts')
plt.tight_layout()
save_fig(fig, "genre_by_type_top20.png")
plt.show()

# 7.4 Top genres in last 3 years (by date_added)
if df['added_year'].notna().any():
    latest = int(df['added_year'].max())
    cutoff = latest - 2
    recent = df[df['added_year'] >= cutoff]
    recent_gen = explode_col(recent, 'listed_in', 'genre').loc[lambda d: d['genre'].notna()]
    top_recent = recent_gen['genre'].value_counts().head(20)
    fig, ax = plt.subplots(figsize=(8,6))
    top_recent.sort_values().plot(kind='barh', ax=ax)
    ax.set_title(f'Top Genres in Last 3 Years (by date_added) — {cutoff} to {latest}')
    ax.set_xlabel('Number of Titles Added')
    plt.tight_layout()
    save_fig(fig, "top_genres_last3years.png")
    plt.show()

# -------------------------
# 8. Talent acquisition
# -------------------------
# 8.1 Top directors
df_directors_full = explode_col(df, 'director', 'director_exploded').loc[lambda d: d['director_exploded'].notna()]
top_directors = df_directors_full['director_exploded'].value_counts().head(20)
fig, ax = plt.subplots(figsize=(8,6))
top_directors.head(10).sort_values().plot(kind='barh', ax=ax)
ax.set_title('Top 10 Directors by Title Count')
ax.set_xlabel('Number of Titles')
plt.tight_layout()
save_fig(fig, "top10_directors.png")
plt.show()

# 8.2 Top actors
df_actors_full = explode_col(df, 'cast', 'actor').loc[lambda d: d['actor'].notna()]
top_actors = df_actors_full['actor'].value_counts().head(20)
fig, ax = plt.subplots(figsize=(8,6))
top_actors.head(10).sort_values().plot(kind='barh', ax=ax)
ax.set_title('Top 10 Actors by Title Count')
ax.set_xlabel('Number of Titles')
plt.tight_layout()
save_fig(fig, "top10_actors.png")
plt.show()

# 8.3 Director-genre pairs (top 20)
dg = explode_col(df, 'director', 'director_exploded')
dg = explode_col(dg, 'listed_in', 'genre').loc[lambda d: d['director_exploded'].notna() & d['genre'].notna()]
dg['director_exploded'] = dg['director_exploded'].str.strip()
dg['genre'] = dg['genre'].str.strip()
dir_gen_pairs = dg.groupby(['director_exploded','genre']).size().sort_values(ascending=False).head(20)
print("\nTop director-genre pairs (top 20):")
display(dir_gen_pairs.reset_index(name='count'))

# 8.4 Missing director/cast counts
missing_director = df['director'].isna().sum()
missing_cast = df['cast'].isna().sum()
print(f"Missing director count: {missing_director}")
print(f"Missing cast count: {missing_cast}")

# -------------------------
# 9. Duration & engagement
# -------------------------
# 9.1 Average movie duration
avg_movie_duration = df.loc[df['type'].str.lower()=='movie','duration_min'].mean()
print(f"Average movie duration: {avg_movie_duration:.2f} minutes")

fig, ax = plt.subplots(figsize=(6,3))
movie_dur = df.loc[df['type'].str.lower()=='movie','duration_min'].dropna()
if not movie_dur.empty:
    ax.boxplot(movie_dur, vert=False)
    ax.set_title('Distribution of Movie Durations (minutes)')
    ax.set_xlabel('Minutes')
    plt.tight_layout()
    save_fig(fig, "movie_duration_boxplot.png")
    plt.show()

# 9.2 Most common seasons for TV shows
tv_seasons = df.loc[df['type'].str.lower()=='tv show','seasons'].dropna().value_counts().sort_index()
if not tv_seasons.empty:
    fig, ax = plt.subplots(figsize=(8,4))
    tv_seasons.head(10).plot(kind='bar', ax=ax)
    ax.set_title('Most common number of seasons (TV Shows)')
    ax.set_xlabel('Number of Seasons')
    ax.set_ylabel('Count')
    plt.tight_layout()
    save_fig(fig, "tv_seasons_common.png")
    plt.show()

# 9.3 Trend in movie durations over release years
movie_dur_by_year = df.loc[df['type'].str.lower()=='movie'].groupby('release_year')['duration_min'].mean().dropna()
if not movie_dur_by_year.empty:
    fig, ax = plt.subplots(figsize=(10,4))
    movie_dur_by_year.plot(kind='line', marker='o', ax=ax)
    ax.set_title('Average Movie Duration by Release Year')
    ax.set_xlabel('Release Year')
    ax.set_ylabel('Average Duration (minutes)')
    plt.tight_layout()
    save_fig(fig, "movie_duration_by_year.png")
    plt.show()

# -------------------------
# 10. Content launch strategy
# -------------------------
# 10.1 Most content added by month
month_counts = df['added_month'].value_counts().sort_index()
month_order = list(range(1,13))
month_counts = month_counts.reindex(month_order).fillna(0)
month_names = [calendar.month_name[m] for m in month_order]
fig, ax = plt.subplots(figsize=(10,4))
ax.bar(month_names, month_counts)
ax.set_title('Titles Added by Month (calendar order)')
ax.set_xlabel('Month')
ax.set_ylabel('Titles Added')
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
save_fig(fig, "titles_added_by_month.png")
plt.show()

# 10.2 Genre distribution across recent years (last 5 added_years)
last_n = 5
if df['added_year'].notna().any():
    max_year = int(df['added_year'].max())
    years = list(range(max_year - (last_n - 1), max_year + 1))
    df_recent = df[df['added_year'].isin(years)]
    df_recent_gen = explode_col(df_recent, 'listed_in', 'genre').loc[lambda d: d['genre'].notna()]
    top_genres_overall = df_genre['genre'].value_counts().head(8).index
    pivot = pd.crosstab(df_recent_gen['added_year'], df_recent_gen['genre'])[top_genres_overall]
    fig = pivot.plot(kind='bar', stacked=True, figsize=(10,6)).get_figure()
    plt.title(f'Genre Distribution across last {last_n} years (stacked)')
    plt.xlabel('Year Added')
    plt.ylabel('Count')
    plt.tight_layout()
    save_fig(fig, "genre_distribution_recent_years.png")
    plt.show()

# 10.3 Countries producing most content in each top-10 genre
top10_genres = df_genre['genre'].value_counts().head(10).index.tolist()
cg = explode_col(df, 'country', 'country_exploded').loc[lambda d: d['country_exploded'].notna()]
cg = explode_col(cg, 'listed_in', 'genre').loc[lambda d: d['genre'].notna()]
cg_top = cg[cg['genre'].isin(top10_genres)]
country_genre_counts = cg_top.groupby(['genre','country_exploded']).size().reset_index(name='count')
# For presentation store top 3 countries per genre
top_countries_per_genre = country_genre_counts.sort_values(['genre','count'], ascending=[True, False]).groupby('genre').head(3)
print("\nTop countries per top-10 genres (sample):")
display(top_countries_per_genre)

# -------------------------
# 11. Save summary CSVs & executive summary
# -------------------------
os.makedirs(OUT_DIR, exist_ok=True)
type_counts.to_frame('count').to_csv(os.path.join(OUT_DIR,'type_counts.csv'))
top_genres.to_frame('count').to_csv(os.path.join(OUT_DIR,'top_genres_top20.csv'))
country_counts.to_frame('count').to_csv(os.path.join(OUT_DIR,'top_countries_top20.csv'))
top_directors.to_frame('count').to_csv(os.path.join(OUT_DIR,'top_directors_top20.csv'))
top_actors.to_frame('count').to_csv(os.path.join(OUT_DIR,'top_actors_top20.csv'))
country_genre_counts.to_csv(os.path.join(OUT_DIR,'country_genre_counts_top10genres.csv'), index=False)
df.to_csv(os.path.join(OUT_DIR,'cleaned_netflix_titles.csv'), index=False)

# Executive summary text
total_titles = len(df)
num_movies = int(type_counts.get('Movie', 0)) if 'Movie' in type_counts.index else 0
num_tv = int(type_counts.get('TV Show', 0)) if 'TV Show' in type_counts.index else 0
summary_lines = [
    f"Total titles: {total_titles:,}",
    f"Movies: {num_movies:,} ({(num_movies/total_titles*100):.1f}%)",
    f"TV Shows: {num_tv:,} ({(num_tv/total_titles*100):.1f}%)",
    f"Top genre overall: {top_genres.index[0] if len(top_genres)>0 else 'N/A'} ({int(top_genres.iloc[0]) if len(top_genres)>0 else 0} titles)",
    f"Top producing country: {country_counts.index[0] if len(country_counts)>0 else 'N/A'} ({int(country_counts.iloc[0]) if len(country_counts)>0 else 0} titles)",
    f"Average movie duration (min): {avg_movie_duration:.1f}" if not np.isnan(avg_movie_duration) else "Average movie duration (min): N/A",
    f"Titles with missing director: {missing_director}",
    f"Titles with missing cast: {missing_cast}",
]
summary_path = os.path.join(OUT_DIR, "executive_summary.txt")
with open(summary_path, "w", encoding='utf-8') as f:
    f.write("\n".join(summary_lines))
print(f"\nSaved executive summary to: {summary_path}")
print("\nQuick executive summary:")
print("\n".join(summary_lines))

# End
