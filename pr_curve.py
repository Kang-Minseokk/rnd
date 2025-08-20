import pickle
import numpy as np
import matplotlib.pyplot as plt

with  open('precision.pkl', 'rb') as f: 
    precision = pickle.load(f)

pr_all = np.mean(np.mean(precision[:, :, :], axis=0), axis=-1)

pr_50 = np.mean(precision[0, :, :], axis=-1)
pr_70 = np.mean(precision[4, :, :], axis=-1)
pr_95 = np.mean(precision[9, :, :], axis=-1)

pr_50_class = precision[0, :, :]

recall =  np.arange(0, 1.01, 0.01)

label_map = {1: 'car_normal', 2: 'car_abnormal', 3: 'factory_inside_normal', 4: 'factory_inside_abnormal', 5: 'factory_outside_normal', 6: 'factory_outside_abnormal', 7: 'fan_normal', 8: 'fan_abnormal', 9: 'panel_normal', 10: 'panel_abnormal', 11: 'person_normal', 12: 'person_abnormal', 13: 'pipe_normal', 14: 'pipe_abnormal', 15: 'ship_normal', 16: 'ship_abnormal', 17: 'tank_normal', 18: 'tank_abnormal', 19: 'valve_normal', 20: 'valve_abnormal'}



plt.plot(recall, pr_all, label = 'IoU@0.5:0.95')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('IoU@0.5:0.95 PR curve')
plt.legend()
plt.savefig('/hd/pr_curve_overall.png')
plt.clf()

plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('PR curve for each IoU threshold')
plt.plot(recall, pr_50, label = 'IoU@0.5')
plt.plot(recall, pr_70, label = 'IoU@0.7')
plt.plot(recall, pr_95, label = 'IoU@0.95')
plt.legend()
plt.savefig('/hd/pr_curve_IoU.png')
plt.clf()

plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('IoU@0.5 PR curve for each category')
for i in range(20):
    plt.plot(recall, pr_50_class[:, i], label=label_map[i+1])
plt.legend(prop={'size':7.5})
plt.savefig('/hd/pr_curve_IoU50_category.png')

