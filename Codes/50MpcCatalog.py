from astropy.table import Table
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

# Load the CSV files
CatalogData = pd.read_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/UCLV1.csv', header=0)
C50MpcData = pd.read_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/Catalogs/50MpcCatalog.csv', header=0)

print('Number of objects in our catalog before cleaning: ', len(CatalogData))
print('Number of objects in 50 Mpc catalog before cleaning: ', len(C50MpcData))

# Apply the cleaning filter
mask = CatalogData['LVG_NAME'].duplicated(keep='first') & CatalogData['LVG_NAME'].notna()
CatalogData = CatalogData[~mask]
C50MpcData = C50MpcData[C50MpcData['bestdist'].notna() & C50MpcData['BMag'].notna() & (C50MpcData['bestdist'] <= 10)]
CatalogData = CatalogData[CatalogData['Dist_avg'].notna() & CatalogData['B_avg'].notna()]

# Calculate absolute magnitude for our catalog and round the relevant columns to 3 decimal places for better matching
CatalogData['B_abs'] = CatalogData['B_avg'] - 25 - 5 * np.log10(CatalogData['Dist_avg'])
CatalogData['B_abs'] = CatalogData['B_abs'].round(3)
CatalogData['ra'] = CatalogData['ra'].round(3)
CatalogData['dec'] = CatalogData['dec'].round(3)
CatalogData['Dist_avg'] = CatalogData['Dist_avg'].round(3)
C50MpcData['BMag'] = C50MpcData['BMag'].round(3)
C50MpcData['bestdist'] = C50MpcData['bestdist'].round(3)
C50MpcData['ra'] = C50MpcData['ra'].round(3)
C50MpcData['dec'] = C50MpcData['dec'].round(3)

print('Number of objects in our catalog after cleaning: ', len(CatalogData))
print('Number of objects in 50 Mpc catalog after cleaning: ', len(C50MpcData))

# TASK #1
# Now we have two cleaned catalogs: CatalogData and C50MpcData. We can now compare them based on their ra and dec values to find matches.
# We will use a tolerance of 0.01 degrees for both ra and dec to consider two objects as a match. This means that if the ra and dec of an object
# in our catalog are within 0.01 degrees of the ra and dec of an object in the 50 Mpc catalog, we will consider them to be the same object.
# Finally, we plot mag vs mag and dist vs dist for the matched objects to see how well they match. We also create a csv file for the matched objects with their names, distances, and magnitudes from both catalogs.
# Compare the two catalogs based on ra and dec
theirdist = []
ourdist = []
theirabs = []
ourabs = []
theirname = []
ourname = []
tolerance = 0.01
for index, row in CatalogData.iterrows():
    ra = row['ra']
    dec = row['dec']
    B_abs = row['B_abs']
    match = C50MpcData[((C50MpcData['ra'] - ra).abs() <= tolerance) & ((C50MpcData['dec'] - dec).abs() <= tolerance)]
    # If 'LVG_NAME' is empty, lets use 'SIMBAD_NAME' instead for our catalog
    if pd.isna(row['LVG_NAME']) and not pd.isna(row['SIMBAD_NAME']):
        row['LVG_NAME'] = row['SIMBAD_NAME']
    if not match.empty:
        theirname.append(match.iloc[0]['objname'])
        ourname.append(row['LVG_NAME'])
        theirdist.append(match.iloc[0]['bestdist'])
        theirabs.append(match.iloc[0]['BMag'])
        ourdist.append(row['Dist_avg'])
        ourabs.append(B_abs)

# Now lets create a csv file for the matched objects
matched_df = pd.DataFrame({
    'UCLV_Name': ourname,
    '50MGC_Name': theirname,
    'UCLV_Dist': ourdist,
    '50MGC_Dist': theirdist,
    'UCLV_BMag': ourabs,
    '50MGC_BMag': theirabs
})
# Before saving, lets sort by their absolute magnitude
matched_df = matched_df.sort_values(by='50MGC_BMag').reset_index(drop=True)
matched_df.to_csv('/Users/ayushdhital/Desktop/UCLV/Data_files/Catalog_misc/Matched_Catalog.csv', index=False)
print('Number of matches based on ra and dec: ', len(theirdist))

# Now lets plot mag vs mag and dist vs dist for the matched objects
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.scatter(ourabs, theirabs, color='blue', s=12, label='Matched Objects')
plt.plot([-21, 0], [-21, 0], color='red', linestyle='--', label='1:1 Line')
plt.xlabel(f'UCLV $M_B$')
plt.ylabel(f'50MGC $M_B$')
plt.title('$B-$ band absolute magnitude comparison')
plt.legend()    
plt.subplot(1, 2, 2)
plt.scatter(ourdist, theirdist, color='green', s=12, label='Matched Objects')
plt.plot([0, 10], [0, 10], color='red', linestyle='--', label='1:1 Line')
plt.xlabel('UCLV Distance (Mpc)')
plt.ylabel('50MGC Distance (Mpc)')
plt.title('Distance Comparison')
plt.legend()
plt.tight_layout()
plt.show()

# END OF TASK #1


# TASK #2
# Here, we create a luminosity function for both catalogs and fit a Schechter function to the bright end of the luminosity function. 
# We then plot the luminosity function and the Schechter fit for both catalogs on the same plot for comparison. 
# We also look at the dim end of the luminosity function to see if there are any differences between the two catalogs.

# Select only objects in range
OurDataBright = CatalogData[(CatalogData['B_abs'] >= -23) & (CatalogData['B_abs'] <= -14)]
TheirDataBright = C50MpcData[(C50MpcData['BMag'] >= -23) & (C50MpcData['BMag'] <= -14)]

# Bins centered at -21, -20.5, -20, ..., -15
bin_width = 0.50
binsbright = np.arange(-22.25, -14.25, bin_width)
bin_centersbright = (binsbright[:-1] + binsbright[1:]) / 2

# Volume of a sphere with radius 10 Mpc
vol = (4/3) * np.pi * 10**3

# Calculate number density
count_ourbright, _ = np.histogram(OurDataBright['B_abs'], bins=binsbright)
phi_ourbright = count_ourbright / (vol * bin_width)
count_theirbright, _ = np.histogram(TheirDataBright['BMag'], bins=binsbright)
phi_theirbright = count_theirbright / (vol * bin_width)

# Schechter function
def schechter(M, phi_star, M_star, alpha):
    beta = 0.4 * (M_star - M)
    return (0.4 * np.log(10) * phi_star * 10**(beta * (alpha + 1)) * np.exp(-10**beta))

# Fit
p0 = [1e-2, -20.5, -1.0]  # Initial guess for (phi_star, M_star, alpha)
popt_ourbright, pcov_ourbright = curve_fit(schechter, bin_centersbright, phi_ourbright, p0=p0, maxfev=10000)
popt_theirbright, pcov_theirbright = curve_fit(schechter, bin_centersbright, phi_theirbright, p0=p0, maxfev=10000)
phi_star_ourbright, M_star_ourbright, alpha_ourbright = popt_ourbright
phi_star_theirbright, M_star_theirbright, alpha_theirbright = popt_theirbright

# Smooth Schechter curve
M_smooth = np.linspace(-22, -10, 100)
schechter_ourbright = schechter(M_smooth, *popt_ourbright)
schechter_theirbright = schechter(M_smooth, *popt_theirbright)

# Now lets look at the dim ones 
# Select only objects in range
OurDataDim = CatalogData[(CatalogData['B_abs'] >= -15) & (CatalogData['B_abs'] <= 0)]
TheirDataDim = C50MpcData[(C50MpcData['BMag'] >= -15) & (C50MpcData['BMag'] <= 0)]

binsdim = np.arange(-14.75, 0.75, bin_width)
bin_centersdim = (binsdim[:-1] + binsdim[1:]) / 2
count_ourdim, _ = np.histogram(OurDataDim['B_abs'], bins=binsdim)
phi_ourdim = count_ourdim / (vol * bin_width)
count_theirdim, _ = np.histogram(TheirDataDim['BMag'], bins=binsdim)
phi_theirdim = count_theirdim / (vol * bin_width)


# Plot of the luminosity function
plt.figure(figsize=(10, 6))
plt.scatter(bin_centersbright, phi_ourbright, marker='o', s=20, color='blue', label='UCLV (Bright)')
plt.scatter(bin_centersbright, phi_theirbright, marker='s', s=20, color='red', label='50MGC (Bright)')
plt.scatter(bin_centersdim, phi_ourdim, marker='P', s=20, color='green', label='UCLV (Dim)')
plt.scatter(bin_centersdim, phi_theirdim, marker='X', s=20, color='magenta', label='50MGC (Dim)')
plt.plot(M_smooth, schechter_ourbright, color='blue', linestyle='--', label='Schechter Fit (UCLV)')
plt.plot(M_smooth, schechter_theirbright, color='red', linestyle='--', label='Schechter Fit (50MGC)')
plt.xlabel('Absolute Magnitude (B-band)')
plt.ylabel('Number Density (Mpc$^{-3}$ mag$^{-1}$)')
plt.title('Luminosity Function')
plt.yscale('log')
plt.axvline(x=-15, color='black', linestyle=':', label='$M_B = -15$')
plt.legend()
plt.show()


# END OF TASK #2


# TASK #3
# Finally, we can also compare the distance and magnitude distributions of the two catalogs to see if there are any differences. 
# We also plot the continuous function for m_B = 15, which is M = -10 - 5*log10(Dist).

ourdist = CatalogData['Dist_avg']
ourabs = CatalogData['B_abs']
theirdist = C50MpcData['bestdist']
theirabs = C50MpcData['BMag']

print('number within -22 to -15 in our catalog: ', len(CatalogData[(CatalogData['B_abs'] >= -22) & (CatalogData['B_abs'] <= -15)]))
print('number within -22 to -15 in 50 Mpc catalog: ', len(C50MpcData[(C50MpcData['BMag'] >= -22) & (C50MpcData['BMag'] <= -15)]))


# Plot of absolute magnitude vs distance
plt.figure(figsize=(10, 6))
ax = plt.gca()
plt.scatter(ourdist, ourabs, s=12, color='blue', label='UCLV', marker='o', alpha=0.7)
plt.scatter(theirdist, theirabs, s=12, color='red', label='50MGC', marker='*', alpha=0.7)
# Plot the continuous function M = -10 - 5*log10(Dist) with dashed line
dist_range = np.linspace(0.01, 10.2, 500)
M_function = -10 - 5 * np.log10(dist_range)
plt.plot(dist_range, M_function, color='green', linewidth=2, linestyle='--', label=r'$m_{B} = 15$')
plt.xlabel('Distance (Mpc)')
plt.ylabel('Absolute Magnitude (B-band)')
plt.title('Absolute Magnitude (B-band) vs Distance')
plt.xlim(-0.5, 10.2)
plt.ylim(-25, -0.5)
ax.invert_yaxis()
plt.legend()
plt.show()

# END OF TASK #3