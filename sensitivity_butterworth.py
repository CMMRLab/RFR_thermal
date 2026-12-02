# -*- coding: utf-8 -*-
"""
@author: Josh Kemppainen
Revision 1.0
December 1, 2026
Michigan Technological University
1400 Townsend Dr.
Houghton, MI 49931

    ****************************************************************
    * Requirements:                                                *
    *   python 3.7+                                                *
    *                                                              *
    * Dependencies:                                                *
    *   python matplotlib module:                                  *
    *    - pip3 install matplotlib (if pip manager is installed)   *
    *                                                              *
    *   python numpy module:                                       *
    *    - pip3 install numpy (if pip manager is installed)        *
    *                                                              *
    *   python scipy module:                                       *
    *    - pip3 install scipy (if pip manager is installed)        *
    ****************************************************************
    * Notes for Anaconda Spyder IDE users:                         *
    *   - If running this from the Anaconda Spyder IDE, before     *
    *     running you will have to turn on the interactive plot    *
    *     if you want the interactive plot to pop-up. You may do   *
    *     this by executing the following command in the console:  *
    *        %matplotlib qt                                        *
    *     Then to turn back on the inline plotting, where the plots*
    *     will appear in the Plots tab execute the following       *
    *     command in the console:                                  *
    *        %matplotlib inline                                    *
    ****************************************************************
"""
##############################
# Import Necessary Libraries #
##############################
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import modules.read_log as read_log
import modules.signals as signals
import modules.rfr_thermal as rfr
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'figure.max_open_warning': 0}) # Will suppress warnings about number of figures


# General plot settings
plt.close('all')
plt.rcParams.update({
    # Main text
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7,

    # Plot text
    'axes.labelsize': 7,
    'axes.titlesize': 7,
    'xtick.labelsize': 6,
    'ytick.labelsize': 6,
    'legend.fontsize': 6,

    # Mathematical text
    'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic',
    'mathtext.bf': 'Arial:bold',

    # Keep fonts editable when exported
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
})




###############
# Data Inputs #
###############
# logfiles to read in using wildcard matching. See second logfole variable
reps     = [1, 2, 3, 4, 5]
logfiles = ['logfiles/heating1/iso/EPON_862_rep_{}_Tg_CTE_hrate_75_temps_175-875K.log.lammps'.format(rep) for rep in reps]



# Set the sections of the logfile to get data from. Sections are counted
# starting from 1 and end at N-sections. The following options are available
# in example format:
#    'all'    get data for all sections from logfile
#    '1'      get data for only section 1 from log file
#    '1,3'    get data for sections 1 and 3 from log file
#    '1-3'    get data for sections 1, 2, and 3 from log file
#    '1-3,5'  get data for sections 1, 2, 3, and 5 from log file
# *NOTE if reading multiple sections from the log file and a column
#  is missing in a certain section, the get_data function will create
#  zeros.*
sections = '4-end' # earlier section are setting up the temperature ramp

# Plot orientation setup for different reasons. Here are the following options
#   plot_orientation = 'long' # makes plot long vertically (good for papers)
#   plot_orientation = 'wide' # makes plot wide vertically (good for presentations)
plot_orientation = 'long'
#plot_orientation = 'wide'


######################
# RFR-thermal inputs #
######################
# KDE weighting expression. Available variables are:
#   bpw = bound-penetration weight
#   rww = normalized rubbery-region width weight
#   rsw = rubbery-region slope divided by the glassy-region slope
#   kw  = effective KDE kernel width
# Combine these variables with NumPy-compatible operations to weight each Tg
# candidate. Set weighting=None to compute an unweighted KDE.
weighting = None
weighting = 'bpw*rww*rsw'

# Select a peak after sorting PDF peak regions by decreasing integrated
# probability: 0 selects the most probable region, 1 the next most probable,
# and negative values use Python-style indexing.
peak_index = 0

# Minimum temperature span used when searching for candidate linear regions,
# in the same units as the temperature data. The IC-grid increment is set to
# half this value below.
min_span = 50

# Optional Tg limits, in the same units as the temperature data. Candidate Tg
# values outside these inclusive limits are skipped. Use None to disable a
# limit. The None assignment is shown as an example; the active lower limit is
# set to 350 below.
min_tg = 350
max_tg = 450


####################
# Filtering inputs #
####################
# Filter settings
# order=<int>, where <int> is the order of the low pass Butterworth filter. Examples:
#   order=2
#   order=3
#
# wn=<float or string>, where <float> is a floating point number between 0 and 1 to set critical frequency, which is the point at which the gain
# drops to 1/sqrt(2) that of the passband (the "-3 dB point"). If you want to control the "true cutoff frequency" instead of the "normalized
# cutoff frequency" you may compute "wn" in the following way:
#     wn = cutoff/nf; where "wn" is the input to the filter, "nf" is the Nyquist frequency, and "cutoff" is the cutoff frequency.
#     nf = 0.5*fs; where "fs" is the sampling frequency (1/delta-x).
#     wn = cutoff/(0.5*fs)
#
# If wn=<string>, the string can be 'op' where 'op' means optimize wn automatically by computing the Power Spectral Density (PSD) and finding where
# the power crosses the mean of the PSD. The following order values are recommend for wn='op':
#   wn='op' and order=2
# Examples:
#   wn=0.1
#   wn=0.5
#   wn=op
#
# quadrant_mirror=<string>, where <string> is in the format 'lo,hi', where lo and hi are integer values (i.e. '1,1', '2,1', ...). The purpose of 
# quadrant_mirror (qm) is to perform quadrant mirroring to reduce the transient edge effects of the start-up and shut-down cost of the convolution
# on either the forward or backwards pass. By mirroring the data at each end, the start-up and shut-down costs of the convolution can be "pushed"
# into data that does not matter. The data is mirrored prior to filtering and then sectioned back to the original data after filtering. The integer
# meanings for lo and hi are described below:
#   +---------+-----------------------------------------------------+-----------------------------------------------------+
#   | integer |                    lo X-data end                    |                    hi X-data end                    |
#   +---------+-----------------------------------------------------+-----------------------------------------------------+
#   |    1    | shuts off mirroring operation at "lo" X-data end    | shuts off mirroring operation at "hi" X-data end    |
#   |    2    | mirrors data "head-to-head" into quadrant 2         | mirrors data "tail-to-tail" and leaves Y-data alone |
#   |    3    | mirrors data "head-to-head" into quadrant 3         | mirrors data "tail-to-tail" and flips Y-data        |
#   |    4    | mirrors data "head-to-tail" and leaves Y-data alone | mirrors data "tail-to-head" and leaves Y-data alone |
#   +---------+-----------------------------------------------------+-----------------------------------------------------+
# When the MD stress-strain response has "slack" it is best to mirror the data into quadrant 2, and when the MD stress-strain response has "no
# slack" it is best to mirror the data into quadrant 3 for the "lo" integer. For the "hi" integer majority of the time the optimal integer is
# 2 and will be rare to deviate to other integers. Additionally the "-p" flag can be added to plot the quadrant mirroring of the data for
# inspection. The default is '1,1' and will be used if not specified. Examples:
#   qm=1,2
#   qm=2,2
#   qm=2,3-p
#   qm=1,4-p
# Additionally the string can be set to "msr" or "msr-p", where msr stands for minimum sum of residuals squared. The sum of residuals
# squared is determined for all permuations and combinations of lo and hi integer values; where which ever Butterworth filtered data has the
# minimum sum of residuals squared between permuations, is the "best quadrants" to use as the mirror (or to not mirror the data at all for
# quadrant 1). This is because the "edge" effects cause the low and high x-range residuals to be larger, when mirrored in the incorrect
# direction. Additionally the "-p" flag can be added to plot the optimized quadrant position and the quadrant mirroring of the data for
# inspection. Examples:
#   qm=msr
#   qm=msr-p
wn    = 'op'
order = 2
quadrant_mirror = 'msr'





#############################
# Read log and show example #
#############################
if __name__ == "__main__":
    
    #-----------------------------------------------------------------------#
    # Set column variables based on strain_direction (dependent on LAMMPS   #
    # logged variables - will need to update based on user setup in LAMMPS) #
    #-----------------------------------------------------------------------#
    volume_column = 'f_vol_ave'  # Time averaged volume
    temperature_column = 'v_ramp_temp'   # Ramp temperature (if you did not log this, use a numpy.linspace() to create it)
    
    
    #------------------------------------------------#
    # Generate global indexes from a given replicate #
    #------------------------------------------------#
    # Select the logfile
    replicate = 3
    logfile = logfiles[reps.index(replicate)]
    
    # Read logfile
    keywords = [volume_column,temperature_column]
    log = read_log.file(logfile, keywords=keywords, pflag=False)
    data = log.get_data(sections, remove_duplicates=True, pflag=False) # {column-name:[list of data]}
    
    # For cooling we need to reverse the lists
    volume      = data[volume_column]
    temperature = data[temperature_column]
    if temperature[-1] < temperature[0]:
        volume.reverse()
        temperature.reverse()
    
    # We will be using NumPy, thus convert to NumPy
    volume      = np.array(volume)
    temperature = np.array(temperature)
    
    # Compute the PSD if wn is set to 'op'
    if str(wn).startswith('op'):
        # Ensure closests y-data point to zero is moved to be zero, such
        # that the DC-offset value makes sense for the mean crossing method
        closests_zero_index = np.argmin(np.abs(volume - 0))
        yshift = -volume[closests_zero_index]
        shifted_volume = volume + yshift
        
        # Compute the PSD for the shifted volume data
        wns, psd = signals.compute_PSD(temperature, shifted_volume)
        mean_psd = np.mean(psd)
        
        # Find where each PSD crosses the mean
        wn_frequency = wns[np.min(np.where(psd < mean_psd)[0])]
        wn_power = psd[np.min(np.where(wns == wn_frequency)[0])]
        cutoff_index = int(np.min(np.where(psd < mean_psd)[0]))
        print('{:<50} {}'.format('Computed normalized cutoff frequency for volume: ', wn_frequency))
    else:
        # Filter the data with a user defined wn value
        wn_frequency = wn
        cutoff_index =  1
        
    # Generate indexes to search (common across all files)
    lo = int(cutoff_index/10)
    hi = int(10*cutoff_index)
    inc = 20
    indexes = [ int(cutoff_index), int(cutoff_index + inc)]
    print('cutoff_index = ', cutoff_index)
    print('lo  = ', lo)
    print('hi  = ', hi)
    print('inc = ', inc)
    for i in range(lo, hi, inc):
        pos = int(cutoff_index + i*2)
        neg = int(cutoff_index - i/2)
        if pos > 0: indexes.append( pos )
        if neg > 0: indexes.append( neg )
    indexes = sorted(indexes)
    print('len(indexes) = {}'.format(len(indexes)))

    
    #---------------------#
    # Analyze the results #
    #---------------------#    
    # Start analysis by iterating over indexes
    replicates = {rep:{'filtered_volumes':[],
                       'glassy_bounds':   [],
                       'glassy_volume':   [],
                       'rubbery_bounds':  [],
                       'rubbery_volume':  [],
                       'glassy_ctes':     [],
                       'rubbery_ctes':    [],
                       'tgs': []
                       } for rep in reps}
    tg_avg, tg_std = [], []
    glassy_cte_avg, glassy_cte_std = [], []
    rubbery_cte_avg, rubbery_cte_std = [], []
    for index in indexes:
        tgs, glassy_ctes, rubbery_ctes = [], [], []
        for rep, logfile in zip(reps, logfiles):
            # Read logfile
            keywords = [volume_column,temperature_column]
            log = read_log.file(logfile, keywords=keywords, pflag=False)
            data = log.get_data(sections, remove_duplicates=True, pflag=False) # {column-name:[list of data]}
            
            # For cooling we need to reverse the lists
            volume      = data[volume_column]
            temperature = data[temperature_column]
            if temperature[-1] < temperature[0]:
                volume.reverse()
                temperature.reverse()
            
            # We will be using NumPy, thus convert to NumPy
            volume      = np.array(volume)
            temperature = np.array(temperature)
        
            # Filter the curve
            wn_test = wns[index]
            filtered_volume, qm_volume = signals.butter_lowpass_filter(temperature, volume, wn_test, order, quadrant_mirror)
            
            # Keep track of data for plotting
            try:
                replicates[rep]['volume'] = volume
                replicates[rep]['temperature'] = temperature
                replicates[rep]['filtered_volumes'].append(filtered_volume)
            
                # Analyze the volume-temperature data
                rfr_out = rfr.full_rfr_thermal(temperature, volume, wn_test, order, quadrant_mirror, 
                                               min_span, min_tg, max_tg, weighting, peak_index,
                                               plot_orientation='', output_style='advanced')
            
                tg, glassy_cte, rubbery_cte, glassy_bounds, glassy_volume, rubbery_bounds, rubbery_volume, temp, tg_kde = rfr_out
                tgs.append(tg[0])
                glassy_ctes.append(glassy_cte*1e6)
                rubbery_ctes.append(rubbery_cte*1e6)
                
                replicates[rep]['tgs'].append( tg )
                replicates[rep]['glassy_ctes'].append( glassy_cte*1e6 )
                replicates[rep]['rubbery_ctes'].append( rubbery_cte*1e6 )
                replicates[rep]['glassy_bounds'].append( glassy_bounds )
                replicates[rep]['glassy_volume'].append( glassy_volume )
                replicates[rep]['rubbery_bounds'].append( rubbery_bounds )
                replicates[rep]['rubbery_volume'].append( rubbery_volume )
            except: pass
            
        # Average results per index
        tgs          = np.array(tgs)
        glassy_ctes  = np.array(glassy_ctes)
        rubbery_ctes = np.array(rubbery_ctes)
        
        # Average the results
        tg_avg.append( float(np.mean(tgs)) )
        tg_std.append( float(np.std(tgs)) )
        
        glassy_cte_avg.append( float(np.mean(glassy_ctes)) )
        glassy_cte_std.append( float(np.std(glassy_ctes)) )
        
        rubbery_cte_avg.append( float(np.mean(rubbery_ctes)) )
        rubbery_cte_std.append( float(np.std(rubbery_ctes)) )
    
    #------------------#
    # Plot the results #
    #------------------#
    # General plot settings
    fs = 10   # Set fontsize
    ms = 6.0  # General marker size (there maybe scaling of these in the plotting code)
    lw = 2.5  # General line-width (there maybe scaling of these in the plotting code)
    plot_dim = 4 # Sub-figure dimensions
    legend_fs_scale = 0.65 # scales legend font size
    label_rel_pos   = (0.02, 0.98)
    
    # Coloring
    tg_color      = 'tab:purple'
    raw_color     = '#bbbbbbff'
    filter_color  = 'dimgray'
    glassy_color  = '#0097A7' #'tab:blue'
    rubbery_color = '#B2182B' #'tab:red'
    inter_color   = 'black'

    
    
    # Set axis label mapping (if not present code will default to LAMMPS column names)
    axis_labels = {} # {'Xdata-colum':'desired X-axis label', 'Ydata-colum':'desired Y-axis label'}
    axis_labels['xunits'] = 'K'
    axis_labels['yunits'] = '$Å^3$'
    axis_labels[volume_column] = 'Volume'
    axis_labels[temperature_column] = 'Temperature'
    
    # Extract axis labels
    xlabel = '{} ({})'.format(axis_labels.get(temperature_column, temperature_column), axis_labels['xunits'])
    ylabel = '{} ({})'.format(axis_labels.get(volume_column, volume_column), axis_labels['yunits'])
    
    # Generate the Figure
    # fig = plt.figure(figsize=(6, 8), layout="constrained")
    # gs = fig.add_gridspec(3, 2)
    dim = 3
    fig  = plt.figure(figsize=(2*dim, 3*dim))
    grid = fig.add_gridspec(nrows=3, ncols=2, height_ratios=(1.0, 1.0, 1.0), hspace=0.42, wspace=0.35)
    
    ax1 = fig.add_subplot(grid[0, 0])
    ax2 = fig.add_subplot(grid[0, 1])
    ax3 = fig.add_subplot(grid[1, 0])
    ax4 = fig.add_subplot(grid[1, 1])
    ax5 = fig.add_subplot(grid[2, :])
    ax6 = ax5.twinx()
    
    # Generate color bar
    color_values = wns[indexes]
    color_map = 'Purples'

    colors = plt.colormaps[color_map](np.linspace(0.35, 0.90, len(color_values)))
    cmap = ListedColormap(colors)
    
    # Give each rate an equal-width step in the colorbar
    color_positions = np.arange(len(color_values))
    color_norm = BoundaryNorm(np.arange(len(color_values) + 1) - 0.5, cmap.N)
    color_mappable = ScalarMappable(norm=color_norm, cmap=cmap)
    color_mappable.set_array([])
    
    # Configure color bar
    cbar = fig.colorbar(color_mappable, ax=ax2, ticks=color_positions, location='right', pad=0.03)
    cbar.ax.set_yticklabels( ['{:.4f}'.format(value) for value in color_values ])
    cbar.ax.tick_params(labelsize=fs*0.9)
    cbar.set_label('Cutoff frequencies', fontsize=fs)
    
    # Extract data from the selected replciate
    selected_replicate = replicates[replicate]
    volume             = selected_replicate['volume']
    temperature        = selected_replicate['temperature']
    filtered_volumes   = selected_replicate['filtered_volumes']
    
    glassy_bounds      = selected_replicate['glassy_bounds']
    glassy_volumes     = selected_replicate['glassy_volume']
    rubbery_bounds     = selected_replicate['rubbery_bounds']
    rubbery_volumes    = selected_replicate['rubbery_volume']
    tgs                = selected_replicate['tgs']
    
    
    # Plot ax1 data
    #--------------    
    ax1.plot(temperature, volume, '.', ms=ms, color=raw_color, zorder=0.1/max(indexes), label='LAMMPS data')
    ax1.set_xlabel(xlabel, fontsize=fs)
    ax1.set_ylabel(ylabel, fontsize=fs)
    ax1.tick_params(axis='both', which='major', labelsize=fs)
    ax1.text(*label_rel_pos, '(a)', transform=ax1.transAxes, fontsize=fs, fontweight='bold', va='top', ha='left')

    ax1.ticklabel_format(
    axis='y',
    style='sci',
    scilimits=(5, 5),   # force a 10^5 multiplier
    useOffset=False,
    useMathText=False,  # displays "1e5"
    )
    ax1.yaxis.get_offset_text().set_fontsize(0.8*fs)
    
    
    # Plot ax2 data
    #--------------
    psd_color = '#4A4A4A' #'tab:blue' #filter_color
    mean_color = '#ff9d3aff'
    wn_color = 'tab:green'
    ax2.stem(wns, psd, linefmt=psd_color, basefmt=psd_color, markerfmt='o', label='$|X(f)|^2/N$')
    for n, index in enumerate(indexes):
        wn_i  = wns[index]
        psd_i = psd[index]
        
        color = colors[n]
        filtered_volume = filtered_volumes[n]
        
        if index == cutoff_index:
            label = 'PSD index: {} ({}$_c$)'.format(index, r'$\omega$')
        else: label = 'PSD index: {}'.format(index)
        label = 'Filtered curve'
        
        #ax1.plot(temperature, filtered_volume, '-', lw=lw/2, color=color, label=label)
        ax1.plot(temperature, filtered_volume, '-', lw=lw, color=color, zorder=1/index, label=label)
        ax2.plot(wn_i, psd_i, 'o', ms=1.1*ms, color=color, mec='black', mew=1.2)
        
    ax2.axhline(mean_psd, color=mean_color, ls='--', lw=2, label='Average power\n * {:.2f}'.format(mean_psd))
    ax2.axvline(wn_frequency, color=mean_color, ls='--', lw=2, label='Cutoff frequency\n * {:.4f}'.format(wn_frequency))
    
    ax2.set_xlabel('Normalized Frequencies (unitless)', fontsize=fs)
    ax2.set_ylabel('Power Spectral Density', fontsize=fs)
    ax2.legend(loc='upper right', bbox_to_anchor=(1, 1), fancybox=True, ncol=1, fontsize=legend_fs_scale*fs)
    ax2.tick_params(axis='both', which='major', labelsize=fs)
    
    plo = -wn_frequency
    phi = 1.1*max(wns[indexes])
    ax2.set_xlim((plo, phi)) # Comment/uncomment for xlimits
    ax2.set_ylim((-0.25*mean_psd, 1.1*max(psd[indexes]))) # Comment/uncomment for xlimits
    ax2.text(*label_rel_pos, '(b)', transform=ax2.transAxes, fontsize=fs, fontweight='bold', va='top', ha='left')
    
    # Add legend to ax1
    legend_entries = {}
    handles, labels = ax1.get_legend_handles_labels()
    for handle, label in zip(handles, labels):
        if label and label not in legend_entries:
            legend_entries[label] = handle
    
    ax1.legend(
        handles=list(legend_entries.values()),
        labels=list(legend_entries.keys()),
        loc='upper right', bbox_to_anchor=(0.8, 1),
        fancybox=True, ncol=1, fontsize=legend_fs_scale*fs)
    
    # Plot ax3 and ax4 data
    #----------------------
    alpha = 0.65
    for n, index in enumerate(indexes):
        wn_i  = wns[index]
        psd_i = psd[index]
        
        color = colors[n]
        filtered_volume = filtered_volumes[n]
        glassy_bound    = glassy_bounds[n]
        glassy_volume   = glassy_volumes[n]
        rubbery_bound   = rubbery_bounds[n]
        rubbery_volume  = rubbery_volumes[n]
        tg              = tgs[n]
        
        label = 'Filtered curve'
        ax3.plot(temperature, filtered_volume, '-', lw=lw, color=color, zorder=1/index, label=label)
        ax4.plot(temperature, filtered_volume, '-', lw=lw, color=color, zorder=1/index, label=label)
        
        vx = [glassy_bound[-1],  tg[0], rubbery_bound[0]]
        vy = [glassy_volume[-1], tg[1], rubbery_volume[0]]
        ax3.plot(vx, vy, '--', lw=lw/2, color=inter_color, zorder=2/index)
        ax4.plot(vx, vy, '--', lw=lw/2, color=inter_color, zorder=2/index)
        
        ax3.plot(*tg, 'p', ms=1.5*ms, color=color, mec='black', mew=1.2, label='$T_g$')
        ax4.plot(*tg, 'p', ms=1.5*ms, color=color, mec='black', mew=1.2, label='$T_g$')
        
        span = max(glassy_bound) - min(glassy_bound)
        ax3.plot(glassy_bound,  glassy_volume,  marker='|', ls='--', ms=ms, lw=lw, color=glassy_color, alpha=alpha, zorder=100/span,  label='Glassy region')
        ax4.plot(glassy_bound,  glassy_volume,  marker='|', ls='--', ms=ms, lw=lw, color=glassy_color, alpha=alpha, zorder=100/span,  label='Glassy region')
        
        span = max(rubbery_bound) - min(rubbery_bound)
        ax3.plot(rubbery_bound, rubbery_volume, marker='|', ls='--', ms=ms, lw=lw, color=rubbery_color, alpha=alpha, zorder=100/span, label='Rubbery region')
        ax4.plot(rubbery_bound, rubbery_volume, marker='|', ls='--', ms=ms, lw=lw, color=rubbery_color, alpha=alpha, zorder=100/span, label='Rubbery region')
    
    ax4.set_xlim(200, 575)
    ax4.set_ylim(1.92e5, 2.35e5)
    ax3.text(*label_rel_pos, '(c)', transform=ax3.transAxes, fontsize=fs, fontweight='bold', va='top', ha='left')
    ax4.text(*label_rel_pos, '(d)', transform=ax4.transAxes, fontsize=fs, fontweight='bold', va='top', ha='left')
    for ax in (ax3, ax4):
        ax.set_xlabel(xlabel, fontsize=fs)
        ax.set_ylabel(ylabel, fontsize=fs)
        ax.tick_params(axis='both', which='major', labelsize=fs)
        
        ax.ticklabel_format(
        axis='y',
        style='sci',
        scilimits=(5, 5),   # force a 10^5 multiplier
        useOffset=False,
        useMathText=False,  # displays "1e5"
        )
        ax.yaxis.get_offset_text().set_fontsize(0.8*fs)
        
    # Collect unique legend entries from ax1 and ax2
    legend_entries = {}
    for ax in (ax3, ax4):
        handles, labels = ax.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            if label and label not in legend_entries:
                legend_entries[label] = handle
    
    # Center the legend over the combined width of ax1 and ax2
    # pos1 = ax3.get_position()
    # pos2 = ax4.get_position()
    # center_x = (pos1.x0 + pos2.x1) / 2
    # legend_y = max(pos1.y1, pos2.y1) + 0.01
    
    # fig.legend(
    #     handles=list(legend_entries.values()),
    #     labels=list(legend_entries.keys()),
    #     loc='lower center',
    #     bbox_to_anchor=(center_x, legend_y),
    #     bbox_transform=fig.transFigure,
    #     ncol=4,
    #     fontsize=legend_fs_scale*fs,
    #     frameon=True,
    # )
    ax3.legend(
        handles=list(legend_entries.values()),
        labels=list(legend_entries.keys()),
        loc='upper right', bbox_to_anchor=(1, 1),
        fancybox=True, ncol=2, fontsize=legend_fs_scale*fs*0.9)
    
    ax4.legend(
        handles=list(legend_entries.values()),
        labels=list(legend_entries.keys()),
        loc='upper right', bbox_to_anchor=(1, 1),
        fancybox=True, ncol=2, fontsize=legend_fs_scale*fs*0.9)
    
    
    # Plot ax5 and ax6 data
    #----------------------
    # rep_alpha = 0.2
    # rep_lw    = 2
    # for n, rep in enumerate(replicates):
    #     data = replicates[rep]
    #     rep_alpha += n/len(replicates)*0.05
    #     ax5.plot(wns[indexes], data['tgs'],          lw=rep_lw, color=tg_color,      alpha=rep_alpha)#, label='Replicate: $T_g$')
    #     ax6.plot(wns[indexes], data['glassy_ctes'],  lw=rep_lw, color=glassy_color,  alpha=rep_alpha)#, label='Replicate: Glassy CTE')
    #     ax6.plot(wns[indexes], data['rubbery_ctes'], lw=rep_lw, color=rubbery_color, alpha=rep_alpha)#, label='Replicate: Rubbery CTE')
    
    # Error bars show the sample standard deviation across available runs at each rate.
    # A rate with only one result has an undefined standard deviation, so its error bar is omitted.
    errorbar_style = dict(capsize=3, elinewidth=1.5, capthick=1.25)
    
    ax5.errorbar(wns[indexes], tg_avg, yerr=tg_std, color=tg_color, fmt='-p', lw=lw, ms=1.35*ms,
                 markeredgecolor='black', markeredgewidth=0.8, label='Average: $T_g$', **errorbar_style)
    ax5.axvline(wn_frequency, color=mean_color, ls='--', lw=2, label='Average power cutoff frequency')
    
    ax6.errorbar(wns[indexes], glassy_cte_avg, yerr=glassy_cte_std, color=glassy_color, fmt='-v', lw=lw, ms=1.35*ms,
                 markeredgecolor='black', markeredgewidth=0.8, label='Average: Glassy CTE', **errorbar_style)
    
    ax6.errorbar(wns[indexes], rubbery_cte_avg, yerr=rubbery_cte_std, color=rubbery_color, fmt='-^', lw=lw, ms=1.35*ms,
                 markeredgecolor='black', markeredgewidth=0.8, label='Average: Rubbery CTE', **errorbar_style)
    
    # ax5.set_xscale('log')
    # ax5.set_yscale('linear')
    # ax6.set_xscale('log')
    # ax6.set_yscale('linear')
    
    ax5.text(*label_rel_pos, '(e)', transform=ax5.transAxes, fontsize=fs, fontweight='bold', va='top', ha='left')
    ax5.set_xlabel('Normalized Cutoff frequencies (unitless)', fontsize=fs)
    ax5.set_ylabel('$T_g$ (K)', fontsize=fs, color=tg_color)
    ax5.tick_params(axis='both', which='major', labelsize=fs)
    ax5.tick_params(axis='y', colors=tg_color)
    ax5.set_ylim(335, 475)
    ax5.set_ylim(345, 455)
    
    ax6.set_ylabel('CTE ($10^{-6}$ K$^{-1}$)', fontsize=fs)    
    ax6.tick_params(axis='y', labelsize=fs)
    ax6.set_ylim(45, 300)
    ax6.set_ylim(45, 255)
    
    # Keep the first handle for each label across both axes.
    # unique_handles = {}
    # for ax in (ax5, ax6):
    #     handles, labels = ax.get_legend_handles_labels()
    #     for handle, label in zip(handles, labels):
    #         unique_handles.setdefault(label, handle)
            
    # # Add one gray line to represent all replicate curves.
    # unique_handles['Replicate data'] = Line2D([], [], color='gray', linestyle='-', lw=rep_lw)
    
    # # Sort labels alphabetically, ignoring capitalization.
    # sorted_labels = sorted(unique_handles, key=str.casefold)
    
    # ax6.legend(
    #     handles=[unique_handles[label] for label in sorted_labels],
    #     labels=sorted_labels,
    #     loc='upper center', bbox_to_anchor=(0.5, 1.0),
    #     ncol=3, fontsize=legend_fs_scale*fs, frameon=True,
    # )
    
    # Combine both lower-axis legends into one centered legend.
    handles5, labels5 = ax5.get_legend_handles_labels()
    handles6, labels6 = ax6.get_legend_handles_labels()
    ax6.legend(handles5 + handles6, labels5 + labels6,
               loc='upper center', bbox_to_anchor=(0.5, 1.0),
               ncol=4, fontsize=legend_fs_scale*fs, frameon=True)
            

            
    
    # Save the figure
    plt.show()
    figname  = 'sensitivity_butterworth.jpeg'
    fig.savefig(figname, bbox_inches='tight', facecolor='white', dpi=600)
    
    