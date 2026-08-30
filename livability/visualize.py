"""Exploratory plots of property types against livability score and area."""

import matplotlib.pyplot as plt
import seaborn as sns

from . import config


def count_plot(df, col, rot=None, switchax=None, size=(8, 6), title=''):
    _ = plt.figure(figsize=size)
    if switchax:
        _ = sns.countplot(y=df[col], order=df[col].value_counts().index)
        _ = plt.title(title, fontsize=25)
        _ = plt.ylabel(col, fontsize=20)
        _ = plt.yticks(fontsize=14, rotation=rot)
    else:
        _ = sns.countplot(x=df[col], order=df[col].value_counts().index)
        _ = plt.title(title, fontsize=25)
        _ = plt.xlabel(col, fontsize=20)
        _ = plt.xticks(fontsize=14, rotation=rot)


def plot_property_type_counts(train_data):
    count_plot(train_data, 'Property_Type', title='Property Types', switchax=True)


def plot_score_by_property_type(train_data):
    plt.figure(figsize=(10, 10))
    ax = sns.barplot(data=train_data, x=train_data['Property_Type'], y=train_data[config.TARGET])
    ax.autoscale_view()
    ax.margins(y=0.5)
    return ax


def plot_area_by_property_type(train_data):
    plt.figure(figsize=(10, 10))
    return sns.barplot(data=train_data, x=train_data['Property_Type'], y=train_data['Property_Area'])


def plot_score_against_area(train_data):
    return sns.lmplot(data=train_data, x="Property_Area", y=config.TARGET,
                      hue='Property_Type', col='Property_Type', col_wrap=3,
                      sharex=False, sharey=False, palette='Paired')
