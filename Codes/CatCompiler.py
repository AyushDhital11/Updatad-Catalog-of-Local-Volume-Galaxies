from astroquery.ipac.ned import Ned
from astroquery.simbad import Simbad
from astropy.table import Table
from astropy.io import ascii
import pandas as pd
import re
import numpy as np
import catalogfncs as fn
data = Table()
simbad = Simbad()
simbad.ROW_LIMIT = -1
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

#**************************** 1. Read all the data files (Five Catalogs to Query) ***********************************
NED_D = '/Users/ayushdhital/Desktop/UCLV/Data_files/Catalogs/NED_D.csv'
Zomgs = ascii.read('/Users/ayushdhital/Desktop/UCLV/Data_files/Catalogs/table_irsa_catalog_search_results.tbl' , format='ipac')
LVG = '/Users/ayushdhital/Desktop/lvg_table1.dat'
#LVG = '/Users/ayushdhital/Desktop/UCLV/Data_files/Catalogs/lvg_table2.dat'
Neuzil = '/Users/ayushdhital/Desktop/UCLV/Data_files/Catalogs/Neuzil.csv'
maxdist = 10.0    # Maximum distance to query objects (Mpc)
mindist = 2.0     # Minimum distance to query objects (Mpc)

#**************************** 2. Process LVG Distance Catalog (Create a LVG table) **********************************
char_rangeslvg = [(0, 18), (19, 27), (27, 34), (107, 112), (60,65), (113,118)] # For NAMES + RA+DEC + DISTANCE + B_MG + DIST_METHOD
extracted_columns = []
start_row = 114
with open(LVG, "r") as infile:
    for i,line in enumerate(infile):
        if i < start_row:
            continue
        if line.strip():
            row = []
            for start, end in char_rangeslvg:
                if len(line) > start:
                    field = line[start:end].strip()
                else:
                    field = ""
                row.append(field)
            extracted_columns.append(row)
print(f"Total entries in LVG file: {len(extracted_columns)}")
extracted_columns = pd.DataFrame(extracted_columns, columns=['LVG_NAME', 'ra', 'dec', 'Dist_LVG (Mpc)', 'B_LVG', 'Method_LVG'])
print(f"Total entries in LVG file after extraction: {len(extracted_columns)}")
# Convert RA and DEC to degrees, Distance and B magnitude to numeric
extracted_columns['ra'] = extracted_columns['ra'].apply(fn.radegree)
extracted_columns['dec'] = extracted_columns['dec'].apply(fn.decdegree)
extracted_columns['Dist_LVG (Mpc)'] = pd.to_numeric(extracted_columns['Dist_LVG (Mpc)'], errors='coerce')
extracted_columns['B_LVG'] = pd.to_numeric(extracted_columns['B_LVG'], errors='coerce')
LVG_Data = extracted_columns[(extracted_columns['Dist_LVG (Mpc)'] <= maxdist)] # Keep only entries with distance <= 10 Mpc
print(f"Total entries in LVG file with distance <= {maxdist} Mpc: {len(LVG_Data)}")

#**************************** 3. Process Neuzil Distance Catalog (Create a Neuzil table) ******************************
cols_to_keep = [0, 1, 6, 8]                                      # column numbers from original file
Neuzil_df = pd.read_csv(Neuzil, skiprows=64, header=None)        # Skip first 64 rows
print(f"Total entries in Neuzil file: {len(Neuzil_df)}")
neuzilcol_names = ['NZ_NAME', 'B_NZ', 'DistM', 'Method_NZ']      # your new column headers
Neuzil_df = Neuzil_df[cols_to_keep].copy()
Neuzil_df.columns = neuzilcol_names
Neuzil_df['DistM'] = pd.to_numeric(Neuzil_df['DistM'], errors='coerce')
DistM_array = Neuzil_df['DistM'].to_numpy()
Nz_dist = 10**((DistM_array-25)/5)                                # Convert distance modulus to distance in Mpc
Neuzil_df['Dist_NZ (Mpc)'] = Nz_dist
Neuzil_Data = Neuzil_df[['NZ_NAME', 'B_NZ', 'Dist_NZ (Mpc)', 'Method_NZ']]
Neuzil_Data = Neuzil_Data[(Neuzil_Data['Dist_NZ (Mpc)'] <= maxdist)]
print(f"Total entries in Neuzil file within 10 Mpc: {len(Neuzil_Data)}")

#**************************** 4. Process ZOMGS Distance Catalog (Create a ZOMGS table) *********************************
# Extract desired columns by name
Zomgs_name = np.array(Zomgs['pgc_name'].data, dtype=str)        # galaxy name
Zomgs_dist = np.array(Zomgs['dist_mpc'].data, dtype=float)      # distance (Mpc)
Zomgs_ra = np.array(Zomgs['ra'].data, dtype=float)              # RA in degrees
Zomgs_dec = np.array(Zomgs['dec'].data, dtype=float)            # DEC in degrees
Zomgs_bmag = np.array(Zomgs['absbtc'].data, dtype=float)        # Absolute B magnitude
Zomgs_appmag = Zomgs_bmag + 5 * np.log10(Zomgs_dist) + 25       # Apparent B magnitude
print(f"Total entries in ZOMGS file: {len(Zomgs_name)}")
Zomgs_Data = pd.DataFrame({'Zomgs_NAME': Zomgs_name, 'Dist_Zomgs (Mpc)': Zomgs_dist,'B_Zomgs': Zomgs_appmag, 'ra': Zomgs_ra, 'dec': Zomgs_dec})
Zomgs_Data = Zomgs_Data[(Zomgs_Data['Dist_Zomgs (Mpc)'] <= maxdist)]
print(f"Total entries in ZOMGS file with distance <= {maxdist} Mpc: {len(Zomgs_Data)}")

#**************************** 5. Add all these tables together **********************************************************
#************************** 5a. Lets first merge LVG, Neuzil, and ZOMGS with SIMBAD Catalogs ****************************
# Clean function removes extra spaces, converts to uppercase, and standardizes names for merging (see the function in catalogfncs.py)
LVG_Data['LVG_NAME'] = fn.clean_data(LVG_Data, 'LVG_NAME')
Neuzil_Data['NZ_NAME'] = fn.clean_data(Neuzil_Data, 'NZ_NAME')
Zomgs_Data['Zomgs_NAME'] = fn.clean_data(Zomgs_Data, 'Zomgs_NAME')
namestoquery = LVG_Data['LVG_NAME'].tolist() + Neuzil_Data['NZ_NAME'].tolist() + Zomgs_Data['Zomgs_NAME'].tolist()
print(f"number in lvg: {len(LVG_Data)}, number in neuzil: {len(Neuzil_Data)}, number in zomgs: {len(Zomgs_Data)}")
Query = simbad.query_objects(namestoquery)["main_id", "user_specified_id", "object_number_id"]
Query_df = Query.to_pandas()
Query_df.rename(columns={'main_id': 'SIMBAD_NAME', 'user_specified_id': 'ORIG_NAME', 'object_number_id': 'OBJ_NUM_ID'}, inplace=True)
Query_df.drop(columns=['OBJ_NUM_ID'], inplace=True)
Query_df = Query_df[['ORIG_NAME', 'SIMBAD_NAME']]
Query_df = Query_df.drop_duplicates() # Drop duplicates drops the duplicates but keeps one entry for each unique object
LVG_Data['LVG_NAME'] = LVG_Data['LVG_NAME'].astype(str).str.upper().str.strip()
Query_df['ORIG_NAME'] = Query_df['ORIG_NAME'].astype(str).str.upper().str.strip()
# Sort LVG_Data, Neuzil_Data, Zomgs_Data, and Query_df by the name column
LVG_Data = LVG_Data.sort_values(by='LVG_NAME')
Neuzil_Data = Neuzil_Data.sort_values(by='NZ_NAME')
Zomgs_Data = Zomgs_Data.sort_values(by='Zomgs_NAME')
Query_df = Query_df.sort_values(by='ORIG_NAME') 
Query_df.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/Catalog_Data/Query_Simbad.csv', index=False)
LVG_Data.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/Catalog_Data/LVG_Data.csv', index=False)
Neuzil_Data.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/Catalog_Data/Neuzil_Data.csv', index=False)
Zomgs_Data.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/Catalog_Data/Zomgs_Data.csv', index=False)
# Strip whitespace from names before merging
Neuzil_Data['NZ_NAME'].str.strip()
Zomgs_Data['Zomgs_NAME'].str.strip()
# Merge function merges with the SIMBAD data with the structure (data1, column in data1, data2, column in data2, drop column = 'ORIG_NAME')
lvgmerged = fn.merge_with_simbad(LVG_Data, 'LVG_NAME', Query_df, 'ORIG_NAME')
nzmerged = fn.merge_with_simbad(Neuzil_Data, 'NZ_NAME', Query_df, 'ORIG_NAME')
zomgsmerged = fn.merge_with_simbad(Zomgs_Data, 'Zomgs_NAME', Query_df, 'ORIG_NAME')
print(f"number in lvg merged: {len(lvgmerged)}, number in neuzil merged: {len(nzmerged)}, number in zomgs merged: {len(zomgsmerged)}")
# Save merged files to CSV as intermediate outputs
lvgmerged = lvgmerged.sort_values(by='LVG_NAME')  
lvgmerged = lvgmerged[['LVG_NAME', 'SIMBAD_NAME', 'ra', 'dec', 'Dist_LVG (Mpc)', 'Method_LVG', 'B_LVG']]
nzmerged = nzmerged.sort_values(by='NZ_NAME')
nzmerged = nzmerged[['NZ_NAME', 'SIMBAD_NAME', 'Dist_NZ (Mpc)', 'Method_NZ', 'B_NZ']]
zomgsmerged = zomgsmerged.sort_values(by='Zomgs_NAME')
zomgsmerged = zomgsmerged[['Zomgs_NAME', 'SIMBAD_NAME', 'ra', 'dec', 'Dist_Zomgs (Mpc)', 'B_Zomgs']]
lvgmerged.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/Catalog_Merged/LVG_Merged.csv', index=False)
nzmerged.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/Catalog_Merged/Neuzil_Merged.csv', index=False)
zomgsmerged.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/Catalog_Merged/Zomgs_Merged.csv', index=False)

#************************** 5b. Now merge LVG + Neuzil first, then merge with ZOMGS ***************************************
# Merge function merges with two data tables with the structure (data1, column in data1, data2, column in data2, drop column)
lvgplusnz = fn.merge_secondstep(lvgmerged, 'LVG_NAME', nzmerged, 'NZ_NAME', 'ORIG_NAME')
zomgsmerged.rename(columns={'SIMBAD_NAME': 'SIM_ZOMGS'}, inplace=True)
lvgplusnz['SIMBAD_NAME'] = lvgplusnz['SIMBAD_NAME'].replace(r'^\s*$', 'NAN', regex=True)
lvgnzzms = fn.merge_secondstep(lvgplusnz, 'SIMBAD_NAME', zomgsmerged, 'SIM_ZOMGS', 'ORIG_NAME')
# Save final merged file to CSV as output
lvgnzzms['SIMBAD_NAME'] = lvgnzzms['SIMBAD_NAME'].replace(r'^\s*$', 'NAN', regex=True)
lvgnzzms = lvgnzzms[['LVG_NAME', 'SIMBAD_NAME', 'Zomgs_NAME', 'ra', 'dec', 'Dist_LVG (Mpc)', 'Method_LVG', 'Dist_NZ (Mpc)', 
                    'Method_NZ', 'Dist_Zomgs (Mpc)', 'B_LVG', 'B_NZ', 'B_Zomgs']]
lvgnzzms = lvgnzzms.sort_values(by='LVG_NAME')
#lvgplusnz.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/Catalog_Merged/LVGNZ.csv', index=False)
lvgnzzms.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/Catalog_Merged/LVGNZZMS.csv', index=False) # Final Merged Catalog
print(f"Total entries in merged LVG+Neuzil+ZOMGS catalog: {len(lvgnzzms)}")


#***************************** 6. Query SIMBAD Database for Galaxies within 10 Mpc *******************************
# Initiate a Tap Query SIMBAD for galaxies with distance < 10 Mpc
name = simbad.query_tap("SELECT main_id as obj_name, ra, dec, dist, unit, otype, method, B, bibcode from " \
"mesDistance JOIN basic ON oid = oidref JOIN allfluxes using(oidref) WHERE otype='Galaxy..' AND"
"(dist < 15 and unit IN ('Mpc')) order by obj_name ", async_job=True)
simbad.add_votable_fields("mesDistance", "ALLFLUXES")
# Convert to pandas DataFrame
simbaddata = name.to_pandas()
print(f"Total entries retrieved from SIMBAD within 15 Mpc: {len(simbaddata)} unique galaxies: {simbaddata['obj_name'].nunique()}")
# Get unique galaxy names
unique_galaxies_sim = simbaddata['obj_name'].unique()
Simbaddata = simbad.query_objects(unique_galaxies_sim[:])
print(f"Total entries retrieved from SIMBAD for unique galaxies: {len(Simbaddata)}")
Simbaddata = Simbaddata[["main_id", "ra", "dec", "mesdistance.dist", "mesdistance.unit", "mesdistance.method", "B"]]
Simbaddata = Simbaddata.to_pandas()
# Strip whitespace from method names first
Simbaddata['mesdistance.method'] = Simbaddata['mesdistance.method'].str.strip()
Simbaddata['mesdistance.unit'] = Simbaddata['mesdistance.unit'].str.strip()
print(f"Found {len(unique_galaxies_sim)} unique galaxies")
# Use the distance selection algorithm from catalogfncs.py to get final SIMBAD catalog
SIMBAD_Catalog = fn.distance_selection_algorithm(Simbaddata, 'main_id', 'mesdistance.dist', 'mesdistance.method', 'mesdistance.unit')
SIMBAD_Catalog = SIMBAD_Catalog.rename(columns={'Dist (Mpc)': 'Dist_SIM (Mpc)','Method': 'Method_SIM','GALAXY': 'GALAXY_SIM', 'ra': 'ra_SIM', 'dec': 'dec_SIM', 'B': 'B_SIM'})
SIMBAD_Catalog = SIMBAD_Catalog[SIMBAD_Catalog['Dist_SIM (Mpc)'] <= maxdist]
SIMBAD_Catalog = SIMBAD_Catalog.sort_values(by = 'GALAXY_SIM')
SIMBAD_Catalog.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/Catalog_Data/SIMBAD_Data.csv', index=False)
print(f"Total entries in final SIMBAD catalog after applying distance selection algorithm: {len(SIMBAD_Catalog)}")

#***************************** Now lets work with the NED_D Data ***************************************
#**************************** 7. EXTRACT THE NED_D DATA FOR ALL < 10 Mpc ***************************
# Read data (skip 12 header lines)
NED_Cat = pd.read_csv(NED_D, skiprows=12, header=0)
print(f"Total number of entries in NED_D.csv: {len(NED_Cat)}")
NED_Cat.rename(columns={'G': 'Galaxy', 'Galaxy ID': 'm-M', 'D': 'Galaxy_num', 'err': 'Distance_Mpc', 'D (Mpc)': 'Method',
    'Method': 'Bibcode', 'm-M': 'Distance_error'}, inplace=True) # The column names were messed up in the original NED_D.csv
grouped = NED_Cat.groupby('Galaxy') # Group by galaxy name to apply filter on each group
print("total unique galaxies in NED_D.csv:", len(grouped))
# Keep only galaxies where *all* distances for each objects in the group < 10 Mpc
filtered_galaxies_ned = [name for name, group in grouped if any(group['Distance_Mpc'] < maxdist)]
print(f"Number of galaxies with any one of distance measurements < {maxdist} Mpc: {len(filtered_galaxies_ned)}")
# Convert list to DataFrame so we can save it
filtered_nedfirst = pd.DataFrame(filtered_galaxies_ned, columns=['Galaxy']) 
#About 34k group objects (might not all be galaxies) have all distance measurements < 10 Mpc

#**************************** 3. APPLY FILTER ON NED DATA ***************************
unwanted_objs = ['HV', 'HiTS', 'OGLE', 'LMC', 'SMC','BS', 'Bol', 'DES', 'EB', 'SKHV', 'SL',
                  'SN', 'SPM', 'MACHO', 'NGC 6822', 'MESSIER 031', 'MESSIER 081']
throw = '|'.join(unwanted_objs)
filtered_nedsecond = filtered_nedfirst[~filtered_nedfirst['Galaxy'].str.contains(throw, flags=re.IGNORECASE, regex=True)]
# Manually add the galaxies back
add_back = pd.DataFrame({'Galaxy': ['NGC 6822', 'MESSIER 031', 'MESSIER 081', 'MESSIER 081 DWARF A', 'LMC', 'SMC']})
# Combine them
Finalned = pd.concat([filtered_nedsecond, add_back], ignore_index=True)
print(f"Number of galaxies after filtering unwanted objects and adding back specific ones: {len(Finalned)}")

#**************************** 4. Take NED data and filter only the ones that SIMBAD calls galaxy ***************************
ned_names = Finalned['Galaxy'].tolist()
simbad.add_votable_fields("OTYPES")
result_table = simbad.query_objects(ned_names)["main_id", "user_specified_id", "object_number_id", "otypes.otype", "ra", "dec"]
NED_df = result_table.to_pandas()
# Rename columns for clarity
NED_df.rename(columns={'main_id': 'SIMBAD_NAME', 'user_specified_id': 'NED_NAME', 'object_number_id': 'NED_NO', 'otypes.otype':'obj_type'}, inplace=True)
NED_Galaxy = NED_df[["SIMBAD_NAME", "NED_NAME", "NED_NO", 'ra', 'dec']].drop_duplicates(subset=['SIMBAD_NAME'], keep='first') # Keep only the first entry for each unique SIMBAD_NAME
# Keep only rows where SIMBAD has a name for the NED object (non-empty SIMBAD_NAME)
missing_df = NED_df[NED_df['SIMBAD_NAME'].str.strip().eq('')]['NED_NAME']
#missing_df.to_csv('/Users/ayushdhital/Desktop/Catalog_second/Data_files/NED_NAMES_NOT_IN_SIMBAD.csv', index=False)
print(f"Number of NED names not found in SIMBAD: {len(missing_df)}")
galaxy_names_simbad = NED_Galaxy['SIMBAD_NAME'].unique().tolist()
print(f"Number of galaxies found in SIMBAD: {len(galaxy_names_simbad)}")
# --- Prepare Astropy Table for TAP query ---
tap_table = Table([galaxy_names_simbad], names=["Galaxy_Names"])
# --- Build TAP query ---
query = """
SELECT b.main_id, b.otype, f.B 
FROM basic AS b
JOIN allfluxes AS f ON b.oid = f.oidref
WHERE b.main_id IN (SELECT Galaxy_Names FROM TAP_UPLOAD.objects)
AND b.otype = 'Galaxy..'
"""
# add f.V, f.u_, f.g_, f.r_, f.i_ and so on for other bands if needed
# --- Submit query ---
result = Simbad.query_tap(query, objects=tap_table)
merged = pd.merge(NED_df,result.to_pandas(),left_on='SIMBAD_NAME',right_on='main_id',how='inner')
merged = merged[["SIMBAD_NAME", "NED_NAME", 'ra', 'dec', 'B']].drop_duplicates(subset=['SIMBAD_NAME'], keep='first') # Keep only the first entry for each unique SIMBAD_NAME
cols_to_round = ['B']
merged[cols_to_round] = merged[cols_to_round].round(2)
print(f"Number of galaxies after applying D < 10 filter: {len(merged)}")


r'''
#**************************** 8. Query Galaxies in NED that SIMBAD cannot find ***************************
nglxy_names = missing_df.tolist()
nglxy_catalog = []
unqueriable = []
for nglxy in nglxy_names:
    nglxy_clean = str(nglxy).strip()
    nglxy_data = NED_Cat[NED_Cat['Galaxy'] == nglxy_clean][['FRN', 'Galaxy']]
    # Convert to string safely and handle NaNs
    frn_values = nglxy_data['FRN'].astype(str).str.strip()
    # If any FRN entry is missing (NaN) or empty string
    if any(frn_values.isna() | (frn_values == '') | (frn_values.str.upper() == 'NAN')):
        nglxy_catalog.append({'GALAXY': nglxy_clean})
    else:
        unqueriable.append({'GALAXY': nglxy_clean})
print(f"Number of NED names that cannot be queried from FRN column: {len(unqueriable)}")
print(f"Number of NED names that can be queried: {len(nglxy_catalog)}")
nglxy_df = pd.DataFrame(nglxy_catalog)
ned_galaxies2 = []
for galaxies in nglxy_df['GALAXY'].tolist():
    ned_result_table = Ned.query_object(galaxies)
    if ned_result_table['Type'] == 'G':
        ned_galaxies2.append({'NED_NAME': galaxies,'ra': ned_result_table['RA'][0],'dec': ned_result_table['DEC'][0],
        'B': ned_result_table['Magnitude and Filter'][0] if 'Magnitude and Filter' in ned_result_table.colnames else None})
print(f"Number of NED_D names that are galaxies according to NED: {len(ned_galaxies2)}")
ned_extra = pd.DataFrame(ned_galaxies2)
# Add all other columns from merged_df but leave them empty ("")
for col in merged.columns:
    if col not in ned_extra.columns:
        ned_extra[col] = np.nan  # empty string, not NaN
# Match column order
ned_extra = ned_extra[merged.columns]
# Combine both datasets
merged_df = pd.concat([merged, ned_extra], ignore_index=True)
merged_df.to_csv('/Users/ayushdhital/Desktop/Catalog_second/Data_files/NEDTEST.csv', index=False)
'''


# Just a test this line below:
merged_df = merged
#***************************** 9. Lets apply the distance algorithm to NED_D ***********************************
# Clean the data first
NED_Cat['Galaxy'] = NED_Cat['Galaxy'].astype(str).str.strip()
merged_df['NED_NAME'] = merged_df['NED_NAME'].astype(str).str.strip()
NED_Catalog = fn.distance_selection_algorithm(NED_Cat, 'Galaxy', 'Distance_Mpc', 'Method', None, merged_df, 'NED_NAME')
print(f"Total entries in final NED catalog after applying distance selection algorithm: {len(NED_Catalog)}")
NED_Catalog = pd.DataFrame(NED_Catalog)
# --- Convert both key columns to consistent uppercase format ---
NED_Catalog.rename(columns={'GALAXY': 'obj_name', 'Dist (Mpc)': 'dist'}, inplace=True)
# --- Merge merged with NED_Catalog on galaxy name ---
merged_df = pd.merge(merged_df,NED_Catalog,left_on='NED_NAME',right_on='obj_name',
    how='left')  # Keep all rows from merged, even if no match in final_df
merged_df.drop(columns=['obj_name'], inplace=True)
merged_df = merged_df[(merged_df['dist'] <= maxdist)]
# --- Round numeric columns before saving ---
cols_to_round_again = ['ra', 'dec', 'B', 'dist']
merged_df[cols_to_round_again] = merged_df[cols_to_round_again].round(4)
merged_df.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/Catalog_misc/Final_NED_D.csv', index=False)
print('total entries in final NED:', len(merged_df))

##**************************** 10. MERGE FINAL NED_D AND SIMBAD DATA TOGETHER ***************************
# --- Rename columns for clarity before merging ---
ned = merged_df.rename(columns={'dist': 'Dist_NED (Mpc)','Method': 'Method_NED'})
# --- Merge using full outer join ---
merged_final = pd.merge(ned, SIMBAD_Catalog,left_on='SIMBAD_NAME', right_on='GALAXY_SIM',how='outer')
# --- Combine coordinate and magnitude columns ---
merged_final['SIMBAD_NAME'] = merged_final['SIMBAD_NAME'].combine_first(merged_final['GALAXY_SIM'])
merged_final['RA'] = merged_final['ra'].combine_first(merged_final['ra_SIM'])
merged_final['DEC'] = merged_final['dec'].combine_first(merged_final['dec_SIM'])
merged_final['B'] = merged_final['B'].combine_first(merged_final['B_SIM'])
merged_final['B'] = merged_final['B'].round(2)
# --- Keep only relevant columns in the requested order ---
final_nedsimcatalog = merged_final[['SIMBAD_NAME', 'NED_NAME', 'RA', 'DEC', 'B', 'Dist_NED (Mpc)', 'Method_NED', 'Dist_SIM (Mpc)', 'Method_SIM']]
# --- Replace NaNs with blanks for readability ---
final_nedsimcatalog = final_nedsimcatalog.fillna('')
# --- Save to CSV ---
final_nedsimcatalog.rename(columns={'B': 'B_SIM'}, inplace=True)
final_nedsimcatalog.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/Catalog_misc/SIMBAD_NED.csv', index=False)
print(f"Total entries in SIMBAD_NED.csv: {len(final_nedsimcatalog)}")
print("Preview:")
print(final_nedsimcatalog.head())

#***************************** Merge the two catalogs now *******************************
final_nedsimcatalog.rename(columns={'SIMBAD_NAME': 'GALAXY_SIM'}, inplace=True)
LVGNZMSNED = pd.merge(lvgnzzms, final_nedsimcatalog, left_on='SIMBAD_NAME', right_on='GALAXY_SIM', how='outer')
LVGNZMSNED['SIMBAD_NAME'] = LVGNZMSNED['SIMBAD_NAME'].fillna(LVGNZMSNED['GALAXY_SIM'])
LVGNZMSNED['ra']          = LVGNZMSNED['ra'].fillna(LVGNZMSNED['RA'])
LVGNZMSNED['dec']         = LVGNZMSNED['dec'].fillna(LVGNZMSNED['DEC'])
LVGNZMSNED.drop(columns=['GALAXY_SIM', 'RA', 'DEC'], inplace=True)
bamg_cols = ['B_SIM', 'B_NZ', 'B_LVG', 'B_Zomgs']
# Convert all to numbers
LVGNZMSNED[bamg_cols] = LVGNZMSNED[bamg_cols].apply(lambda x: pd.to_numeric(x, errors='coerce'))
# Now take the mean
dist_cols = ['Dist_SIM (Mpc)', 'Dist_NED (Mpc)', 'Dist_LVG (Mpc)', 'Dist_NZ (Mpc)', 'Dist_Zomgs (Mpc)']
LVGNZMSNED[dist_cols] = LVGNZMSNED[dist_cols].apply(lambda x: pd.to_numeric(x, errors='coerce'))
#LVGNZMSNED['B_avg'] = LVGNZMSNED[bamg_cols].mean(axis=1)
LVGNZMSNED['B_avg'] = LVGNZMSNED[['B_SIM', 'B_NZ', 'B_LVG', 'B_Zomgs']].mean(axis=1)
LVGNZMSNED['B_median'] = LVGNZMSNED[['B_SIM', 'B_NZ', 'B_LVG', 'B_Zomgs']].median(axis=1)
LVGNZMSNED['Dist_avg'] = LVGNZMSNED[['Dist_SIM (Mpc)', 'Dist_NED (Mpc)', 'Dist_LVG (Mpc)', 'Dist_NZ (Mpc)', 'Dist_Zomgs (Mpc)']].mean(axis=1)
print(f"Total entries in Final_Catalog.csv: {len(LVGNZMSNED)}")
print("Number of objects within 10 Mpc based on average distance: ", len(LVGNZMSNED[LVGNZMSNED['Dist_avg'] <= maxdist]))
#LVGNZMSNED.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/UCLV1.csv', index=False)
#print(f"Total entries in Final_Catalog_AF.csv: {len(FINAL)}")

#***************************** END OF CODE ***********************************
#******************** Lets fill the ra and dec of all galaxies ***************
print('number of unique entries in final catalog:', len(LVGNZMSNED['SIMBAD_NAME'].unique()))
print('Number with empty dec:', len(LVGNZMSNED[LVGNZMSNED['dec'].isna()]))
empty_dec = LVGNZMSNED[LVGNZMSNED['dec'].isna()]['SIMBAD_NAME'].tolist()
# Query SIMBAD for RA/Dec
Queryforradec = simbad.query_objects(empty_dec)["main_id", "ra", "dec"]
Queryforradec_df = Queryforradec.to_pandas()
Queryforradec_df.rename(columns={'main_id': 'SIMBAD_NAME'}, inplace=True)
# Merge and update empty values
Queryforradec_df = Queryforradec_df.drop_duplicates()
print(f"Number of entries with RA/Dec from SIMBAD: {len(Queryforradec_df)}")
print(f"Number of galaxies before merging RA/Dec: {len(LVGNZMSNED)}")
LVGNZMSNED = LVGNZMSNED.merge(Queryforradec_df, on='SIMBAD_NAME', how='left', suffixes=('', '_new'))
print(f"Number of galaxies after merging RA/Dec: {len(LVGNZMSNED)}")
# Fill empty ra/dec with new values
LVGNZMSNED['ra'] = LVGNZMSNED['ra'].fillna(LVGNZMSNED['ra_new'])
LVGNZMSNED['dec'] = LVGNZMSNED['dec'].fillna(LVGNZMSNED['dec_new'])
# Drop the temporary columns
LVGNZMSNED = LVGNZMSNED.drop(columns=['ra_new', 'dec_new'])
# Drop duplicates again just in case
#LVGNZMSNED = LVGNZMSNED.drop_duplicates(subset=['LVG_NAME'], keep='first')
LVGNZMSNED = LVGNZMSNED.sort_values(by='SIMBAD_NAME',key=lambda x: x.eq('').astype(int) + x.eq('NAN').astype(int))
LVGNZMSNED = LVGNZMSNED[['SIMBAD_NAME', 'LVG_NAME', 'Zomgs_NAME', 'NED_NAME', 'ra', 'dec', 'Dist_LVG (Mpc)', 'Method_LVG',
                        'Dist_SIM (Mpc)','Method_SIM', 'Dist_NED (Mpc)', 'Method_NED', 'Dist_NZ (Mpc)', 'Method_NZ', 
                        'Dist_Zomgs (Mpc)', 'B_LVG', 'B_SIM', 'B_NZ', 'B_Zomgs', 'B_avg', 'B_median', 'Dist_avg']]
LVGNZMSNED.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/UCLV.csv', index=False)
print(f"Total entries in Final_Catalog.csv: {len(LVGNZMSNED)}")