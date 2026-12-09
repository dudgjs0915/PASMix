from sklearn import metrics
import numpy as np


def parse_metric_for_print(metric_dict):
    if metric_dict is None:
        return "\n"
    str = "\n"
    str += "================================ Each dataset best metric ================================ \n"
    for key, value in metric_dict.items():
        if key != 'avg':
            str= str+ f"| {key}: "
            for k,v in value.items():
                str = str + f" {k}={v} "
            str= str+ "| \n"
        else:
            str += "============================================================================================= \n"
            str += "================================== Average best metric ====================================== \n"
            avg_dict = value
            for avg_key, avg_value in avg_dict.items():
                if avg_key == 'dataset_dict':
                    for key,value in avg_value.items():
                        str = str + f"| {key}: {value} | \n"
                else:
                    str = str + f"| avg {avg_key}: {avg_value} | \n"
    str += "============================================================================================="
    return str


def get_test_metrics(y_pred, y_true, img_names):
    y_pred = y_pred.squeeze()
    # For UCF, where labels for different manipulations are not consistent.
    y_true[y_true >= 1] = 1

    unique_classes = np.unique(y_true)

    # auc
    if unique_classes.size < 2:
        auc = None
        eer = None
    else:
        fpr, tpr, _ = metrics.roc_curve(y_true, y_pred, pos_label=1)
        auc = metrics.auc(fpr, tpr)
        # eer
        fnr = 1 - tpr
        eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    # ap
    ap = metrics.average_precision_score(y_true, y_pred)
    # acc
    prediction_class = (y_pred > 0.5).astype(int)
    correct = (prediction_class == np.clip(y_true, a_min=0, a_max=1)).sum().item()
    acc = correct / len(prediction_class)

    # class-wise accuracy for AIGI detection
    y_true_bin = np.clip(y_true, a_min=0, a_max=1)
    real_mask = (y_true_bin == 0)
    fake_mask = (y_true_bin == 1)
    real_acc = (prediction_class[real_mask] == 0).mean() if real_mask.any() else np.nan
    fake_acc = (prediction_class[fake_mask] == 1).mean() if fake_mask.any() else np.nan

    return {
        'acc': acc,
        'real_acc': real_acc,
        'fake_acc': fake_acc,
        'auc': auc,
        'eer': eer,
        'ap': ap
    }
