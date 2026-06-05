from astroquery.simbad import Simbad
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.table import Table
import pandas as pd
import re
import numpy as np
data = Table()
simbad = Simbad()
simbad.ROW_LIMIT = -1

# Task 1: Identify duplicates based on coordinates and create a CSV file with the duplicate pairs

Catalog = pd.read_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/UCLV.csv', skiprows=0, header=0)
RA = Catalog['ra'].tolist()
DEC = Catalog['dec'].tolist()
print('number of entries in Catalog :', len(RA))
DataGal = Simbad.query_region(SkyCoord(ra=RA*u.degree, dec=DEC*u.degree), radius=20*u.arcsec)
DataGal = DataGal.to_pandas()
simbad.add_votable_fields("OTYPES")
print('number of data entries :', len(DataGal))
object_names_simbad = DataGal['main_id'].unique().tolist()
print('number of unique objects in DataGal :', len(object_names_simbad))

# --- Prepare Astropy Table for TAP query ---
tap_table = Table([object_names_simbad], names=["Galaxy_Names"])
# --- Build TAP query ---

query = """
SELECT b.main_id, b.otype, b.ra, b.dec, f.B
FROM basic AS b
JOIN allfluxes AS f ON b.oid = f.oidref
WHERE b.main_id IN (SELECT Galaxy_Names FROM TAP_UPLOAD.objects)
AND b.otype = 'Galaxy..'
"""

# --- Submit query ---
result = Simbad.query_tap(query, objects=tap_table)
result = result.to_pandas()
result.drop(columns = ['otype'], inplace=True)
print('number of entries that are galaxies in SIMBAD :', len(result))
Catalog['SIMBAD_NAME'] = Catalog['SIMBAD_NAME'].astype(str).str.strip().str.upper()
result['main_id'] = result['main_id'].astype(str).str.strip().str.upper()
simbadnames1 = result['main_id'].tolist()
simbadnames2 = Catalog['SIMBAD_NAME'].tolist()
print('number of matching SIMBAD names between DataGal and result :', len(set(simbadnames1) & set(simbadnames2)))
print('Number of Names in SIMBAD but not in Final Catalog:', len(set(simbadnames1) - set(simbadnames2)))
Newones = list(set(simbadnames1) - set(simbadnames2))
result_new = result[result['main_id'].isin(Newones)]

duplicates = []
for i in range(len(Catalog)):
    for j in range(len(result_new)):
        if (abs(Catalog['ra'].iloc[i] - result_new['ra'].iloc[j]) < 20/3600 and 
            abs(Catalog['dec'].iloc[i] - result_new['dec'].iloc[j]) < 20/3600):
            c1 = SkyCoord(Catalog['ra'].iloc[i]*u.deg, Catalog['dec'].iloc[i]*u.deg)
            c2 = SkyCoord(result_new['ra'].iloc[j]*u.deg, result_new['dec'].iloc[j]*u.deg)
            sep_arcsec = c1.separation(c2).arcsec
            duplicates.append({
                'SIMBAD_NAME_1': Catalog['SIMBAD_NAME'].iloc[i],
                'LVG_NAME_1': Catalog['LVG_NAME'].iloc[i],
                'SIMBAD_NAME_2': result_new['main_id'].iloc[j],
                'RA_1': Catalog['ra'].iloc[i],
                'DEC_1': Catalog['dec'].iloc[i],
                'RA_2': result_new['ra'].iloc[j],
                'DEC_2': result_new['dec'].iloc[j],
                'Separation_arcsec': sep_arcsec
            })
if duplicates:
    duplicates_df = pd.DataFrame(duplicates)
    duplicates_df.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/Catalog_misc/Duplicate_pairs.csv', index=False)
    print(f"Saved {len(duplicates)} duplicate pairs to Duplicate_pairs.csv")
else:
    print("No duplicates found")

# End of Task 1



# Task 2: Clean the catalog by merging the duplicate entries based on coordinates and names
# This is a python code to clean the catalog by merging the duplicate entries based on coordinates and names
# Date : 2026-06-03

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

#**************************** 1. Read the Duplicate Pairs data ***********************************
duplicate_pairs = pd.read_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/Catalog_misc/Duplicate_pairs.csv')
print(f"Total rows in duplicate_pairs.csv: {len(duplicate_pairs)}")

# --- Filter rows where SIMBAD_NAME_1 is 'NAN' ---
nan_rows = duplicate_pairs[duplicate_pairs['SIMBAD_NAME_1'].astype(str).str.strip() == 'NAN']
print(f"Rows with SIMBAD_NAME_1 = 'NAN': {len(nan_rows)}")

# --- Function to extract all numbers from a string ---
def extract_numbers(text):
    """Extract all numeric sequences from a string"""
    if pd.isna(text):
        return []
    # Find all sequences of digits
    numbers = re.findall(r'\d+', str(text))
    return numbers

# --- Find matches where LVG_NAME_1 numbers are in SIMBAD_NAME_2 ---
matches = []

for idx, row in nan_rows.iterrows():
    lvg_name = str(row['LVG_NAME_1']) if pd.notna(row['LVG_NAME_1']) else ''
    simbad_name_2 = str(row['SIMBAD_NAME_2']) if pd.notna(row['SIMBAD_NAME_2']) else ''
    
    # Extract numbers from both names
    lvg_numbers = extract_numbers(lvg_name)
    simbad2_numbers = extract_numbers(simbad_name_2)
    
    # Check if all LVG numbers appear in SIMBAD_NAME_2 (as substrings)
    if lvg_numbers and all(num in simbad_name_2 for num in lvg_numbers):
        matches.append({
            'Index': idx,
            'LVG_NAME_1': lvg_name,
            'SIMBAD_NAME_2': simbad_name_2,
            'LVG_numbers': lvg_numbers
        })

# --- Optional: Save to CSV ---
if matches:
    matches_df = pd.DataFrame(matches)
    output_file = '/Users/ayushdhital/Desktop/UCLV/Data_files/Catalog_misc/Matching_entries.csv'
    matches_df.to_csv(output_file, index=False)
    
    # Load UCLV.csv
    final_catalog = pd.read_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/UCLV.csv')
    print(f"Total rows in UCLV.csv: {len(final_catalog)}")
    
    # Create a mapping dictionary: LVG_NAME_1 -> SIMBAD_NAME_2
    lvg_to_simbad = {match['LVG_NAME_1']: match['SIMBAD_NAME_2'] for match in matches}
    
    # Track updates
    updates_made = 0
    
    # Update SIMBAD_NAME for matching LVG_NAME entries
    for lvg_name, new_simbad in lvg_to_simbad.items():
        # Find rows where LVG_NAME matches
        mask = final_catalog['LVG_NAME'].astype(str).str.strip() == lvg_name.strip()
        num_matches = mask.sum()
        
        if num_matches > 0:
            # Get old SIMBAD_NAME value(s)
            old_simbad = final_catalog.loc[mask, 'SIMBAD_NAME'].unique()
            
            # Update SIMBAD_NAME
            final_catalog.loc[mask, 'SIMBAD_NAME'] = new_simbad
            updates_made += num_matches
    
    if updates_made > 0:
        # Save updated catalog
        output_catalog = '/Users/ayushdhital/Desktop/UCLV/Data_files/UCLV1.csv'
        final_catalog.to_csv(output_catalog, index=False)
    else:
        print("No matching LVG_NAME entries found in UCLV1.csv")
else:
    print("No matches found to update.")

# End of Task 2

# Task 3: Create two new catalogs filtered from UCLV1. 
# First catalog will have objects brighter than 15 mag in apparant B-band (UCLV2)
# Second catalog will have bright objects such that -22 <= M_B <= -15 which we shall use to find MLLVAs (UCLV3)
final_cat = pd.read_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/UCLV1.csv')
mag15cat = final_cat[(final_cat['B_avg'] <= 15) & (final_cat['B_avg'].notna())]
print(f"Total entries in UCLV2 (B_avg <= 15): {len(mag15cat)}")
mag15cat.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/UCLV2.csv', index=False)

# Lets now look at mag15cat and find the absolute B-band magnitude for each object
# We shall then filter objects with -22 <= M_B <= -15 and 2 <= Dist_avg <= 10 to create UCLV3 which we will use to find MLLVAs in TNG50-1

mag15cat['B_abs'] = mag15cat['B_avg'] - 25 - 5 * np.log10(mag15cat['Dist_avg'])
bright_cat = mag15cat[(mag15cat['B_abs'] >= -22) & (mag15cat['B_abs'] <= -15) & (mag15cat['Dist_avg'] >= 2)]
print(f"Total entries in UCLV3 (-22 <= M_B <= -15): {len(bright_cat)}")
bright_cat.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/UCLV3.csv', index=False)