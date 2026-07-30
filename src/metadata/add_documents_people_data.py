"""
Geniza Data Enrichment Pipeline
--------------------------------
This script processes manuscript alignment data by crossing it with two primary sources:
1. Document Metadata: Adds dates, locations, and document descriptions.
2. People Metadata: Identifies names within tags and adds biographical details.

The script is designed to maintain the original row count of the alignment file
while enriching each line with the relevant data.
"""
######### Imports #########
import pandas as pd
######### Imports End #########
######### Global Vars #########
BASE_FILE = 'aligned_pairs.csv'
DOCS_FILE = 'documents.csv'
OUTPUT_FILE_DOCS = 'aligned_pairs_with_data.csv'
# Interim file used as input for people enrichment
INPUT_FILE = 'aligned_pairs_with_data.csv'
PEOPLE_FILE = 'people.csv'
OUTPUT_FILE = 'aligned_pairs_with_data_people.csv'
######### Global Vars End #########
######### Functions #########

def merge_csv_data():
    """
    Merges document-level metadata (dates, locations, descriptions) from
    the Github Documents file into the  line-level alignment file based on
    the 'shelfmark' column.
    Standardizes date formats and ensures missing values are represented as 'N/A'.
    """
    try:
        # 1. Load the CSV files
        df_base = pd.read_csv(BASE_FILE)
        df_docs = pd.read_csv(DOCS_FILE)
        print(f"Loaded {len(df_base)} rows from base file.")
        # 2. Define and select metadata columns to import from the documents
        # file
        cols_to_import = [
            'shelfmark',
            'tags',
            'doc_date_standard',
            'inferred_date_standard',
            'origin',
            'destination',
            'location',
            'description'
        ]
        # Validation: Ensure all requested columns exist in the source documents file
        missing_cols = [c for c in cols_to_import if c not in df_docs.columns]
        if missing_cols:
            print(f"Error: Columns not found in {DOCS_FILE}: {missing_cols}")
            return
        df_docs_subset = df_docs[cols_to_import]
        # 3. Deduplication
        # Ensure each shelfmark appears only once in the metadata subset to prevent
        # unintended row duplication during the merge.
        df_docs_subset = df_docs_subset.drop_duplicates(subset=['shelfmark'])
        # 4. Perform the Merge (Left Join)
        # Use a left join to ensure every line in the base alignment file is
        # preserved, even if no metadata exists for that shelfmark.
        merged_df = pd.merge(
            df_base,
            df_docs_subset,
            on='shelfmark',
            how='left'
        )
        # 5. Standardize Date Formats
        # Transforms date ranges (e.g., '1100/1105') into a standardized dash
        # format ('1100-1105').
        date_columns = ['doc_date_standard', 'inferred_date_standard']
        for col in date_columns:
            # Convert column to string; handle 'nan' artifacts from pandas
            # before replacement
            merged_df[col] = merged_df[col].astype(str).replace('nan', None)
            # Replace slashes with dashes for range standardization
            merged_df[col] = merged_df[col].str.replace('/', '-', regex=False)
        # 6. Handle missing values
        # Replace all null values with 'N/A' string for consistent downstream
        # processing.
        merged_df = merged_df.fillna("N/A")
        # 7. Save the enriched document data
        merged_df.to_csv(OUTPUT_FILE_DOCS, index=False, encoding='utf-8-sig')
        print(f"Success! Saved merged data to: {OUTPUT_FILE_DOCS}")
        print(f"Final row count: {len(merged_df)}")
    except FileNotFoundError as e:
        print(f"Error: One of the files was not found: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")


def enrich_with_people_data_collapsed():
    """
    Identifies person names within the 'tags' column and joins biographical
    information (gender, roles) from the Github People file.
    If multiple people are identified in a single row's tags, their information
    is 'collapsed' into a single cell, separated by semicolons (;) to maintain
    the original row count.
    """
    try:
        # 1. Load the files
        df_base = pd.read_csv(INPUT_FILE)
        df_people = pd.read_csv(PEOPLE_FILE)
        # Create a temporary unique index to ensure we can map aggregated data
        # back to the exact original rows.
        df_base['temp_id'] = range(len(df_base))
        # 2. Prepare People Registry
        # Rename 'description' to 'person_description' to avoid naming conflicts
        # with the 'description' column already present in the documents file.
        df_people_subset = df_people[
            ['name', 'gender', 'social_roles', 'description']].copy()
        df_people_subset = df_people_subset.rename(
            columns={'description': 'person_description'})
        df_people_subset = df_people_subset.drop_duplicates(subset=['name'])
        # 3. Process Tags (Explode Logic)
        # To match names against the registry, temporarily treat every
        # individual tag as its own row.
        df_temp = df_base[['temp_id', 'tags']].copy()
        # Split the comma-separated string into a list
        df_temp['tag_list'] = df_temp['tags'].astype(str).str.split(',')
        # Explode: Expand the list so each tag gets its own row temporarily
        df_temp = df_temp.explode('tag_list')
        # Strip whitespace for accurate string matching (e.g., ' Moses' -> 'Moses')
        df_temp['tag_list'] = df_temp['tag_list'].str.strip()
        # 4. Match Tags against People file
        # Inner join ensures we only keep tags that successfully match a person
        # name.
        merged_temp = pd.merge(
            df_temp,
            df_people_subset,
            left_on='tag_list',
            right_on='name',
            how='inner'
        )
        # 5. Re-Collapse Data (Aggregation)
        # Group back by the original row ID and join multiple people's data
        # with '; '
        # Example: Two people 'A' and 'B' become 'A; B' in the name column.
        aggregated_people = merged_temp.groupby('temp_id').agg({
            'name': lambda x: '; '.join(x.astype(str)),
            'gender': lambda x: '; '.join(x.astype(str)),
            'social_roles': lambda x: '; '.join(x.astype(str)),
            'person_description': lambda x: '; '.join(x.astype(str))
        }).reset_index()
        # 6. Merge aggregated person data back to the primary dataframe
        final_df = pd.merge(df_base, aggregated_people, on='temp_id',
                            how='left')
        # 7. Final Cleanup
        final_df = final_df.drop(columns=['temp_id'])
        final_df = final_df.fillna("N/A")
        # 8. Save the final file enriched with both document and people data
        final_df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
        print(f"Success! Saved efficient data to: {OUTPUT_FILE}")
        print(f"Total rows: {len(final_df)} (Original row count preserved)")
    except Exception as e:
        print(f"An error occurred: {e}")

######### Execution #########
if __name__ == "__main__":
    # Step 1: Add document metadata
    merge_csv_data()
    # Step 2: Add person metadata (collapsed format)
    enrich_with_people_data_collapsed()