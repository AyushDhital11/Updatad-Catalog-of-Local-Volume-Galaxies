import pandas as pd
import numpy as np
import re

#***************************** This is to clean the data ***********************************

def clean_data(catalogname, columnname):
    return (
        catalogname[columnname]
        .astype(str)
        .str.strip()
        .str.upper()
        .str.replace(r'^ESO\D*(\d{3})\D*(\d{3})$', r'ESO\1-\2', regex=True)
        .str.replace(r'HIPASS\W*J?(\d{4})([+-]\d{2})(?![A-Z])', r'HIPASS J\1\2', regex=True)
        .str.replace(r'PANDAS\W*(\d+)', r'PAndAS-\1', regex=True)
        .str.replace(r'(PANDAS?|PAndAS)\W*C0?(\d)', r'PAndAS-Cand-\2', regex=True)
        .str.replace(r'MCG\W*([+-]\d{2})\W*(\d{2})\W*(\d{3})', r'MCG\1-\2-\3', regex=True)
        .str.replace(r'CGCG\W*(\d{3})\W*(\d{3})', r'Z \1-\2', regex=True)
        .str.replace(r'LEO\W*(\w+)', r'LEO \1', regex=True, flags=re.IGNORECASE)
        .str.replace(r'(\[CKT2009\])\s*D(\d{4}[+-]\d{2})', r'\1 DJ\2', regex=True)  
        .str.replace(r'\b(bootes|bts|cas|cam)\s*(\d+|[IVXLCDM]+)\b', lambda m: f"{m.group(1).upper()} {m.group(2)}", regex=True, flags=re.IGNORECASE)
        .str.replace(r'\bcam([a-dA-D])\b', lambda m: f"CAM {m.group(1).upper()}", regex=True, flags=re.IGNORECASE)
        .str.replace(r'\bsex([a-b]|dsph)\b', lambda m: f"SEX {m.group(1).upper()}", regex=True, flags=re.IGNORECASE)
        .str.replace(r'\bHOLM([IVXLCDM]+)\b', lambda m: f"HOLMBERG {m.group(1)}", regex=True)
        .str.replace(r'WHI-', 'WHI ', regex=False)
        .str.replace(r'\bA0554\+07\b', 'PGC138836', regex=True)
        .str.replace(r'\bPAVO\b', 'NAME PAVO DWARF GALAXY', regex=True)
        .str.replace(r'\bA0952\+69\b', 'PGC028759', regex=True)
        .str.replace(r'\bANTLIA\b(?!\s+(II|B|2))', 'PGC029194', regex=True)
        .str.replace(r'\bANTLIA\s+(II|B|2)\b', r'NAME ANTLIA \1 DWARF GALAXY', regex=True)
        .str.replace(r'\bAPPLESI\b', 'NAME APPLES 1', regex=True)
        .str.replace(r'\bAQUARIUS\s+2\b', 'NAME AQUARIUS II', regex=True)
        .str.replace(r'\bCARINA\b(?!\s+(II|III))', 'PGC019441', regex=True)
        .str.replace(r'\bCARINA\s+(II|III)\b', r'NAME CARINA \1 DWARF GALAXY', regex=True)
        .str.replace(r'\bCENA-MM-DW(\d+)\b', r'[CSC2014] CenA-MM-Dw\1', regex=True)
        .str.replace(r'^CEN\s*(A|N)\b', r'NAME CEN \1', regex=True)
        .str.replace(r'\bCEPHEUS\s*1\b', 'NAME CEPHEUS 1', regex=True)
        .str.replace(r'\bCETUS\b(?!\s+III)', 'PGC3097691', regex=True)
        .str.replace(r'\bCETUS\s+III\b', 'NAME CETUS III DWARF GALAXY', regex=True)
        .str.replace(r'\bCIRCINUS\b', 'NAME CIRCINUS GALAXY', regex=True)
        .str.replace(r'\bCOMA\s*(I)\b', r'NAME COMA DWARF GALAXY', regex=True)
        .str.replace(r'\bCOMA\s*(P)\b', r'NAME COMA P', regex=True)
        .str.replace(r'\bCORVUS\s*A\b', 'NAME CORVUS A GALAXY', regex=True)
        .str.replace(r'\bCRATER\b', 'NAME LEAVENS I', regex=True)
        .str.replace(r'\bCRATER\s*2\b', 'NAME CRATER II DWARF GALAXY', regex=True)
        .str.replace(r'\bCVN\s*(I|II)\b', r'NAME CVN \1 DSPH', regex=True)
        .str.replace(r'\bD1005\+68\b', '[SBS2017] D1005+68', regex=True)
        .str.replace(r'\bDO\s*([IVXLCDM]+)\b', r'NAME DO \1 DWARF GALAXY', regex=True)
        .str.replace(r'\bDRACO\b', 'NAME DRACO DWARF GALAXY', regex=True)
        .str.replace(r'\bEridanus\s*(2|3)\b',lambda m: f"Eridanus {'II' if m.group(1)=='2' else 'III'}", regex=True,flags=re.IGNORECASE)
        .str.replace(r'^DW\s*([12])\b', r'DWINGELOO \1', regex=True)
        .str.replace(r'\bFM\s*1\b', 'PGC3097828', regex=True)
        .str.replace(r'\bFORNAX\b', 'MCG-06-07-001', regex=True)
        .str.replace(r'\bHEDGEHOG\b', 'NAME HEDGEHOG GALAXY', regex=True)
        .str.replace(r'\bHOROLOGIUM\s*1\b', 'NAME HOR I', regex=True)
        .str.replace(r'\bHOROLOGIUM\s*2\b', 'NAME HOR II', regex=True)
        .str.replace(r'\bHERCULES\b', 'NAME HERCULES DWARF GALAXY', regex=True)
        .str.replace(r'\bGRAPES\b', '[PBT2019] 2509', regex=True)
        .str.replace(r'\bGR\s*8\b', 'GRDG 8', regex=True)
        .str.replace(r'\bGR\s*34\b', 'GRDG 34', regex=True)
        .str.replace(r'\bPERSEUS\s*I\b', 'NAME PER I DWARF GALAXY', regex=True)
        .str.replace(r'\bSMDG1103517\+284120\b', 'SMDG J1103517+284120', regex=True)
        .str.replace(r'\bSCULPTOR\b', 'NAME SCULPTOR DWARF GALAXY', regex=True)
        .str.replace(r'\bSCULPTOR\s*(A|B|C)\b', r'NAME SCULPTOR \1 DWARF GALAXY', regex=True)
        .str.replace(r'\bRETICULUM\s*2\b', 'NAME RET II', regex=True)
        .str.replace(r'\bKIM\s*2\b', 'KIM 2', regex=True)
        .str.replace(r'\bPISCES\s*(A|B)\b', r'[TGG2015] PISCES \1', regex=True)
        .str.replace(r'\bSAG DIR\b', 'NAME SGR DIG', regex=True)
        .str.replace(r'\bSAG DSPH\b', 'NAME SDG', regex=True)
        .str.replace(r'(?<!\[)KKH\s*(\d+)\b', r'[KKH2001] \1', regex=True)
        .str.replace(r'\bKKR\s*(\d+)\b', r'[KKR99] \1', regex=True)
        .str.replace(r'\bKKSG\s*(\d+)\b', r'[KKS2000] \1', regex=True)
        .str.replace(r'\bKSP-DW(\d+)\b', r'[PMZ2017] KSP-DW\1', regex=True)
        .str.replace(r'\bLEG\s*(\d+)\b', r'[KK2004] LEG \1', regex=True)
        .str.replace(r'\bLSBC\s*D(\d+-\d+)\b', r'ESDO \1', regex=True)
        .str.replace(r'^\[KK98\]\s*(\d+)\b', r'[KK98A] \1', regex=True, flags=re.IGNORECASE)
        .str.replace(r'(?<!\[)\bKK\s*(\d+)\b', r'[KK98A] \1', regex=True)
        .str.replace(r'\bWLM\b', 'NAME WLM GALAXY', regex=True)
        .str.replace(r'\bWILLMAN\s*1\b', 'NAME WILLMAN 1', regex=True)
        .str.replace(r'\bVIRGO\s+(I|III)\b', r'NAME Vir \1', regex=True)
        .str.replace(r'\bUMA\s+(I|II)\b', r'NAME UMa \1 Galaxy', regex=True)
        .str.replace(r'\bUMIN\b', 'NAME UMI', regex=True)
        .str.replace(r'\bUGCA127SAT\b', 'UGCA 127 SAT', regex=True)
        .str.replace(r'\bTUCANA\s*(B)\b', r'NAME TUCANA B', regex=True)
        .str.replace(r'\bTUCANA\s*(2)\b', r'NAME TUC II', regex=True)
        .str.replace(r'\bTUCANA\b(?!\s*(1|2|II|B))', r'NAME TUC GALAXY', regex=True)
        .str.replace(r'\bSUCD1\b', '[HSF2009] SUCD1', regex=True)
        .str.replace(r'\bSOMBRERO\s*DWA\b', 'NAME SOMBRERO', regex=True)
        .str.replace(r'^(DW\d{4}[+-]\d{2})$', r'[MJB2015] \1', regex=True)
        .str.replace(r'\bMB\s*([13])\b', r'[MB95] \1', regex=True)
        .str.replace(r'\bHYDRUS\s*1\s*DW\b','Name Hydrus I',regex=True)
        .str.replace(r'\bPGC5057221\b', 'WHI B0619-07', regex=True)
        .str.strip()
    )
#***************************** This is to convert the RA and DEC into degrees in LVG ********
# Convert Declination to degrees in LVG 
def decdegree(dec_str):
    sign = -1 if dec_str.startswith('-') else 1
    dec_str = dec_str.lstrip('+-')
    deg = int(dec_str[:2])
    arcmin = int(dec_str[2:4])
    arcsec = int(dec_str[4:6])
    decimal = deg + arcmin / 60 + arcsec / 3600
    return round(sign * decimal, 5)

# Convert Right Ascension from hhmmss format to degrees in LVG
def radegree(ra_str):
    ra_str = ra_str.strip()
    hour = int(ra_str[:2])
    minute = int(ra_str[2:4])
    second = int(ra_str[4:6])
    degrees = 15 * (hour + minute / 60 + second / 3600)
    return round(degrees, 5)


#***************************** This is to merge the data ***********************************
#***************************** 1. Merging Catalogs with SIMBAD FIRST ***********************
def merge_with_simbad(catalogname, catalog_column, query_data, query_column):
    merged_catalog = pd.merge(catalogname, query_data, left_on=catalog_column, right_on=query_column, how='left')
    merged_catalog.drop(columns='ORIG_NAME', inplace=True)
    merged_catalog = merged_catalog.drop_duplicates()
    return merged_catalog

#***************************** 2. Merging Catalogs after first merge ***************************
def merge_secondstep(data1, data1col, data2, data2col, drop_column):
    """
    Merge two catalogs and clean columns according to these rules.
    Steps performed:
    1. Drop ORIG_NAME 
    2. Outer merge on two dataframes (eg. LVG_NAME and NZ_NAME)
    3. If LVG_NAME is missing but NZ_NAME is present → replace LVG_NAME with NZ_NAME
    4. For SIMBAD_NAME_x, fill missing values with SIMBAD_NAME_y
    5. Drop SIMBAD_NAME_y, NZ_NAME, ORIG_NAME
    6. Rename SIMBAD_NAME_x → SIMBAD_NAME
    """
    # Work on a copy to avoid modifying original inputs
    data1cpy = data1.copy()
    data2cpy = data2.copy()
    if drop_column in data1cpy.columns:
        data1cpy.drop(columns=[drop_column], inplace=True)
    merged = data1cpy.merge(data2cpy, left_on=data1col, right_on=data2col, how='outer')
    mask = merged[data1col].isna() & merged[data2col].notna()
    merged.loc[mask, data1col] = merged.loc[mask, data2col]
    ydrops = ['SIMBAD_NAME', 'ra', 'dec']
    for col in ydrops:
        if f"{col}_x" in merged.columns and f"{col}_y" in merged.columns:
            merged[f"{col}_x"] = merged[f"{col}_x"].fillna(merged[f"{col}_y"])
            merged.drop(columns=[f"{col}_y"], inplace=True)
            merged.rename(columns={f"{col}_x": f"{col}"}, inplace=True)
    cols_to_drop = [c for c in [data2col, drop_column] if c in merged.columns]
    merged.drop(columns=cols_to_drop, inplace=True)
    return merged

#***************************** This is the distance algorithm to be used for SIMBAD and NED_D ***************************
def distance_selection_algorithm(datatable, name_column, distance_column, method_column, distance_unit=None, datatable2=None, name_column2=None):
    method_priority = [
    ['Cep','Ceph','Cepheids'],                    # Group 1: Highest priority
    ['T-RGB','T-RDB','TRGB'],                     # Group 2: T-RGB and T-RDB are the same in SIMBAD
    ['SBF'],                                        # Group 3: Surface Brightness Fluctuations
    ['T-F','Tully-Fisher'],                        # Group 3: Next priority
    ['redshift']                                    # Group 4: Lowest priority
    ]
    final_catalog = []
    if datatable2 is not None and name_column2 is not None:
        unique_galaxies = datatable2[name_column2].unique()
    else:
        unique_galaxies = datatable[name_column].unique()
    print(f"Total unique galaxies to process: {len(unique_galaxies)}")
    for galaxy in unique_galaxies:
        # This is for SIMBAD (Need to filter only Mpc units)
        if distance_unit is not None:
            datatable[distance_unit] = datatable[distance_unit].str.strip()
            galaxy_data = datatable[(datatable[name_column] == galaxy) & (datatable[distance_unit] == 'Mpc')]
        else:
            galaxy_data = datatable[datatable[name_column] == galaxy][[name_column, distance_column, method_column]]
        if galaxy_data.empty:
            print(f"Warning: No data found for galaxy {galaxy}. Skipping...")
            continue
        available_methods = galaxy_data[method_column].str.strip().unique()
        selected_method = None
        selected_distance = None
        for method_group in method_priority:
            method_measurements = galaxy_data[galaxy_data[method_column].str.strip().isin(method_group)]
            count = len(method_measurements)
            if count >= 2:
                selected_method = method_group[0]
                selected_distance = method_measurements[distance_column].mean()
                break
        if selected_method is None:
            selected_method = ', '.join(galaxy_data[method_column].unique())
            selected_distance = galaxy_data[distance_column].mean()
        basic_info = galaxy_data.iloc[0]
        entry = {'GALAXY': galaxy,
                 'Dist (Mpc)': selected_distance,
                 'Method': selected_method}
        if 'ra' in basic_info and 'dec' in basic_info and 'B' in basic_info:
            entry['ra'] = basic_info['ra']
            entry['dec'] = basic_info['dec']
            entry['B'] = basic_info['B']
        final_catalog.append(entry)
    return pd.DataFrame(final_catalog)