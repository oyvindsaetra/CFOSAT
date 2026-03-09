from IPython import get_ipython
get_ipython().magic('reset -sf')

import numpy as np
from numpy import unravel_index
import netCDF4
from netCDF4 import Dataset
import datetime
import matplotlib.pyplot as plt
from matplotlib import colormaps

pi = np.pi
deg2rad = pi/180.
rad2deg = 180./pi
g = 9.81

#CFO_File = 'CFO_OP06_SWI_L2PBOX_F_20230102T230024_20230103T003326.nc'
#CFO_Path = '/lustre/storeB/project/fou/om/patrikb/tmp_OS/data/spec/'
## On my home area due to maintenance on storeB
CFO_Path = '/home/oyvinds/tmp_OS/data/spec/'



#  Index=  449  Lat:  61.4  lon:  -1.69 SWH=  4.222865 dates=  2023-01-15 18:06:34
#CFO_File = 'CFO_OP06_SWI_L2PBOX_F_20230115T164628_20230115T182027.nc'
#index = 449

#Index=  522  Lat:  68.55  lon:  -9.39 SWH=  4.5865803 dates=  2023-01-15 08:49:09
#CFO_File = 'CFO_OP06_SWI_L2PBOX_F_20230115T071602_20230115T084937.nc'
#index = 522

#Index=  445  Lat:  74.82  lon:  6.36 SWH=  2.5586395 dates=  2023-01-15 16:35:22
#CFO_File = 'CFO_OP06_SWI_L2PBOX_F_20230115T151553_20230115T164629.nc'
#index = 445

#Index=  450  Lat:  62.05  lon:  -2.12 SWH=  3.8133698 dates=  2023-01-15 18:06:45
#CFO_File = 'CFO_OP06_SWI_L2PBOX_F_20230115T164628_20230115T182027.nc'
#index=  450

#Index=  21  Lat:  53.59  lon:  -19.54 SWH=  5.4264073 dates=  2023-01-15 08:53:16
CFO_File = 'CFO_OP06_SWI_L2PBOX_F_20230115T084937_20230115T093121.nc'
index = 21

time_index = index

ncfile = CFO_Path + CFO_File
nc = netCDF4.Dataset(ncfile)

posneg = 0      # Side of the box, 0=right, 1=left (usually n_posneg = 2)
partition = 1   # Chose partition of spectrum by mask (1,-1 and 0). npartitions = 3
param_swh = 0   # In variable "wave_param": Significant wave height
param_pl = 1    # In variable "wave_param": Peak wave length
param_pd =2     # In variable "wave_param": Peak directions
#######

k_dim = nc.dimensions["nk"]
nk = len(k_dim)
phi_dim = nc.dimensions["n_phi"]
m_phi = len(phi_dim)
box_dim = nc.dimensions["n_box"]
n_box = len(box_dim)

#### Read and set time
seconds_spec = nc.variables["time_spec_l2"][:]
seconds = seconds_spec[posneg,:]
hrs = np.zeros(n_box)
hrs=seconds/3600.               
reference_date = datetime.datetime(2000, 1, 1)
dates=[reference_date + datetime.timedelta(hours=h) for h in hrs]
#### Read Lat and lon #
latitude = nc.variables["lat_nadir_l2"][:]
longitude = nc.variables["lon_nadir_l2"][:]
#### Read wave number spectra
k_spectra = nc.variables["k_spectra"][:] 
phi_vector =  nc.variables["phi_vector"][:]
pp_mean = nc.variables["pp_mean"][:]
mask = nc.variables["mask_spectrum"][:]
wave_param = nc.variables["wave_param"][:]
SWH = wave_param[param_swh,posneg,:]
SWH_EC = nc.variables["swh_ecmwf"][:]
SWH_ECMWF = SWH_EC[posneg,:]
peak_wavelength = wave_param[param_pl,posneg,:]
peak_direction = wave_param[param_pd,posneg,:]

Cg = 0.5*np.sqrt(g/k_spectra)
lamda = 2.*pi/k_spectra
frequencies = np.sqrt(g*k_spectra)/(2.*pi)
directions = phi_vector
 
nfreq = nk
mdir = m_phi
lat = latitude[index]
lon = longitude[index]

##### From K-spectrum
#####################################################

K2D = np.empty((m_phi,nk))
mask_sp =  np.empty((m_phi,nk))
for n in range(nk):
    for m in range(m_phi):
        K2D[m,n] = pp_mean[n,m,posneg,index]/k_spectra[n]
        mask_sp[m,n] = mask[n,m,partition,posneg,index]

K1D = np.zeros(nk)
dphi = 10.0*deg2rad
for n in range(nk):   
    K1D[n] = np.trapz(K2D[:,n],dx=dphi)

Eobs = np.trapz(K1D,x=k_spectra)
Hs_obs = 4.*np.sqrt(Eobs)
#Emax = np.max(K1D)

Kmax = np.amax(K2D)
maxind = unravel_index(K2D.argmax(), K2D.shape)
dr_max = maxind[1]
kw_max = maxind[0]
peak_len = 2.*pi/k_spectra[kw_max]
peak_dir = directions[dr_max]

print ('Hs my k-calculation: ',Hs_obs,' Hs from wave_param: ',SWH[index], '  posneg: ', posneg)
print("calculated peak wave length: ", peak_len, "  from wave_param: ",peak_wavelength[index] )
print("calculated peak direction: ", peak_dir, "  from wave_param: ",peak_direction[index] )
################################################

F2D = np.empty((mdir,nfreq))
factor = 8*np.pi**2/g
for n in range(nfreq):
    for m in range(mdir):
        F2D[m,n] = factor*frequencies[n]*K2D[m,n]

Fmax = np.amax(F2D)
maxind = unravel_index(F2D.argmax(), F2D.shape)
drMAX = maxind[0]
frMAX = maxind[1]

####### FOR TESTING: PLOT SPECTRUM AND MASK ####
#fig, ax = plt.subplots(1, 1)
#
#fmask = ax.contourf(frequencies, directions, mask_sp)
#fig.colorbar(fmask)
#plt.show()
#
#Kmax = np.amax(F2D)
#Kmin = np.amin(F2D)
#Klevels = np.linspace(Kmin, Kmax, 30)
#fig, ax = plt.subplots(1, 1) 
#Kspec = ax.contourf(frequencies, directions, F2D) 
#fig.colorbar(Kspec)
#plt.show()
###############################################


##### Calculate 1-D Spectrum ##########
F1D = np.zeros(nfreq)
#dphi = 10.0*deg2rad
phi = phi_vector*deg2rad
for n in range(nfreq):   
    F1D[n] = np.trapz(F2D[:,n],x=phi)
        
Eobs = np.trapz(F1D,x=frequencies)    
Hs_obs = round(4.*np.sqrt(Eobs),2)
#Emax = np.max(F1D)
print ('Hs my f-calculation: ',Hs_obs,' Hs from wave_param: ',SWH[index] )
Hs_obs = SWH[index]

P_freq = np.sqrt( g/(2.*np.pi*peak_wavelength[index]) )
P_dir = directions[drMAX] + 180.
if P_dir > 360. :
    P_dir = P_dir -360.

#### ROTATE ####
########### PLOT 1-D SPECTRUM
hour = dates[time_index].hour
hour = "{:02d}".format(hour)
minute = dates[time_index].minute
minute = "{:02d}".format(minute)
title = 'CFOSAT Wave spectrum: ' + str(dates[time_index].year) + '-' + str(dates[time_index].month) + '-' + str(dates[time_index].day) + '  ' +  hour + ':' + minute
position = ' Lat: ' + str(round(lat,2)) + ' Lon: ' + str(round(lon,2))
title = title + position
print(title)
fimax = nfreq
freq_plot = frequencies[0:fimax]
Fplot_1D = 0.5*F1D[0:fimax]
plt.plot(freq_plot, Fplot_1D,color = 'b')
plt.xlabel("Frequency (Hz)")
plt.ylabel("F(f) (m²/Hz)")
#
title2 = "Significat wave height = "  + str(round(Hs_obs,1)) + ' m'
title3 = "Peak at f =" + str(round(P_freq,3))+' Hz,' + " and dir = " + str(round(P_dir,0)) + ' deg'
plt.title(title + '\n' + title2 +"\n" + title3, loc = 'left')
plt.show()
#
########### PLOT 2D ###############

print('Plotting wave spectrun for: ', 'lat= ',round(lat,2),' lon= ',round(lon,2),' date= ',dates[index] )
title_txt = title
nmax = nfreq - 10

Dr = [float(f) for f in directions]
Fq = [float(f) for f in frequencies]

Ednew =np.empty((nmax, mdir+1))
for m in range(mdir):
    for n in range(nmax):
        Ednew[n,m] = (factor*frequencies[n]*pp_mean[n,m,posneg,index]/k_spectra[n])
        #if mask_sp[m,n] < 0 :
        if mask_sp[m,n] > 0 :
            Ednew[n,m] = 0.

Ednew[:,mdir] = Ednew[:,0]

thetas = np.zeros(mdir+1)
thetas[0:mdir] = Dr
thetas[mdir] = thetas[mdir-1] + 15.0

Edmax = np.amax(Ednew)
Edmin = np.amin(Ednew)
Edfloat = float(Edmax)

fig = plt.figure(figsize=(11,11))

contour_levels = np.linspace(Edmin, Edmax, 30)
ax = plt.subplot(111, polar=True)
ax.set_theta_direction(-1)
ax.set_theta_zero_location("N")

direc, freq = np.meshgrid(np.radians(thetas),Fq[0:nmax])
Ednew = Ednew[0:nmax,:]
colorax = ax.contourf(direc, freq, Ednew, contour_levels)
fig.colorbar(colorax)

#list(colormaps)
#colorax.set_cmap(plt.cm.inferno_r)

colorax.set_cmap(plt.cm.ocean_r)
#colorax.set_cmap(plt.cm.Blues)

#colorax.set_cmap(plt.cm.PuBu)
#colorax.set_cmap(plt.cm.PuBuGn)
#colorax.set_cmap(plt.cm.afmhot_r)
#colorax.set_cmap(plt.cm.hot_r)


plt.title(title_txt,fontsize=16) #, y=1.11)
ax.set_xticklabels(('N', 'NE', 'E', 'SE','S', 'SW', 'W', 'NW'))

plt.show()
