# Copyright (c) 2026 Yuanhai Zhang and contributors
# SPDX-License-Identifier: MIT


import matplotlib
import matplotlib.pyplot as plt
import numpy as np

#for chinese font
from matplotlib.font_manager import FontProperties
#matplotlib.rcParams['font.family'] = 'SimHei'
M=32
task_num = 1000
x = [10,20,30,40,50,60,70]

# my method
proposed_result = []
base_result = []
base_u_result = []
graham_para_result = []



for V in x:
    file_name = "./results/results_V{}_M32_{}tasks.txt".format(V,task_num)
    file = open(file_name,'r')
    try:
        proposed_result.append(list(map(float,file.readline().rstrip('\n').split(' ')))[0:task_num] )
        base_result.append(list(map(float,file.readline().rstrip('\n').split(' ')))[0:task_num] )
        base_u_result.append(list(map(float,file.readline().rstrip('\n').split(' ')))[0:task_num] )
        graham_para_result.append(list(map(float,file.readline().rstrip('\n').split(' ')))[0:task_num] )

    finally:
        file.close()
######################################

#base_u as the background



proposed_data = [[0.0 for i in range(task_num)] for j in range(len(x))]
base_data = [[0.0 for i in range(task_num)] for j in range(len(x))]
graham_data = [[0.0 for i in range(task_num)] for j in range(len(x))]

propose_less_background = 0
base_less_background = 0
graham_less_bround = 0

for j in range(len(x)):
    for i in range(task_num):
        try:
            proposed_data[j][i] = proposed_result[j][i]/base_u_result[j][i]
            base_data[j][i] = base_result[j][i]/base_u_result[j][i]
            graham_data[j][i] = graham_para_result[j][i]/base_u_result[j][i]
        except IndexError:
            if j != 0 or len(proposed_result[j]) != 998:
                raise
            if i == 998:
                print("Archived V=10 contains 998 tasks; retaining original zero padding for the paper plot.")
        if proposed_data[j][i] > 1:
            propose_less_background +=1
        if base_data[j][i] > 1:
            base_less_background += 1
        if graham_data[j][i] > 1:
            graham_less_bround += 1

print("propose_less_background: ", propose_less_background)
print("base_less_background: ", base_less_background)
print("graham_less_bround: ",graham_less_bround)

average_proposed = []
average_base = []
average_graham = []


for i in range(len(x)):
    average_proposed.append(sum(proposed_data[i])/task_num)
    average_base.append(sum(base_data[i])/task_num)
    average_graham.append(sum(graham_data[i])/task_num)


print("Proposed: ",average_proposed, sum(average_proposed)/len(x))
print("Base: ",average_base, sum(average_base)/len(x))
print("Graham: ",average_graham, sum(average_graham)/len(x))



gap_proposed_base= []
gap_proposed_graham = []
gap_base_graham = []
for i in range(len(x)):
    gap_proposed_base.append((average_base[i]-average_proposed[i])/average_base[i])
    gap_proposed_graham.append((average_graham[i] - average_proposed[i])/average_graham[i])
    gap_base_graham.append((average_graham[i] - average_base[i])/average_graham[i])

print('gap_proposed_base',gap_proposed_base,sum(gap_proposed_base)/len(x))
print('gap_proposed_graham',gap_proposed_graham,sum(gap_proposed_graham)/len(x))
print('gap_base_graham',gap_base_graham,sum(gap_base_graham)/len(x))




#plot start
fig = plt.figure(figsize=(8,3.5))
ax = fig.add_subplot(facecolor='white')

# 蓝橙绿
color_list = ["#357CB3",'#636363',"#e8967a"]

x_labels = x
legend_labels = ['Greedy', 'Graham_para','Proposed']#,'Up_early','Long_up','Long_early']
length = len(x_labels)
x_loc = np.arange(length)
group_number = len(legend_labels)
total_width = 0.7
box_total_width = total_width * 0.85
interval_total_width = total_width * 0.15
box_width = box_total_width / group_number

###################################################
if group_number == 1:
    interval_width = interval_total_width
else:
    interval_width = interval_total_width / (group_number - 1)

###################################################
if group_number % 2 == 0:
    x1_box = x_loc - (group_number / 2 - 1) * box_width - box_width / 2 - (group_number / 2 - 1) * interval_width - interval_width / 2
else:
    x1_box = x_loc - ((group_number - 1) / 2) * box_width - ((group_number - 1) / 2) * interval_width
x_list_box = [x1_box + box_width * i + interval_width * i for i in range(group_number)]
boxplot_data = [base_data,graham_data, proposed_data]
bp = dict()
for i in range(len(boxplot_data)):
    #######################
    bp[i]=plt.boxplot(boxplot_data[i], positions=x_list_box[i], widths=box_width, patch_artist=True,
               medianprops={'lw': 1, 'color': 'black'},
               boxprops={'facecolor': color_list[i], 'edgecolor': 'black'},
               capprops={'lw': 1, 'color': 'black'},
               whiskerprops={'ls': '-', 'lw': 1, 'color': 'black'},
               showfliers=False, zorder=1)
plt.grid(True, ls=':', color='b', alpha=0.3)
plt.xticks(x_loc,x_labels, fontsize=15)
y_labels =[0,0.2,0.4,0.6,0.8,1.0]
y_loc = [0,0.2,0.4,0.6,0.8,1.0]
plt.yticks(y_loc,y_labels, fontsize=15)


plt.ylabel('Normalized Makespan', fontsize=15)
plt.xlabel('Number of Vertex', fontsize=15)

plt.legend([bp[0]["boxes"][0],bp[1]["boxes"][0],bp[2]["boxes"][0]],legend_labels,loc='lower left',  ncol=3,  fontsize=14)

# 设置x轴范围
plt.xlim((-0.5,6.5))
# 设置y轴范围
plt.ylim((0.35, 1.03))

#plt.axis([1.65-2,5.35-2,0.58,1.06])
fig.tight_layout()
plt.show()

plt.savefig("./Figures/Figure_V.pdf")

plt.close()

print("*"*20)

print('done')