import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error as mse, mean_absolute_error as mae

def process_main_page():
    show_statistics()

    
def show_statistics():
    st.sidebar.text("Загрузите базовый csv файл c предсказаниями и истинными метками")
    uploaded_file = st.sidebar.file_uploader("Choose a file", key = 1)

    st.sidebar.text("Загрузите новый csv файл c предсказаниями")
    uploaded_file_new = st.sidebar.file_uploader("Choose a file", key = 2)

    if uploaded_file:
        df = pd.read_csv(uploaded_file)

        if "true_values" in df.columns:
            mae_val = round(mae(df.true_values, df.predictions), 3)
            rmse_val = round(mse(df.true_values, df.predictions)**0.5, 3)
            metrics = pd.DataFrame({"MAE": [mae_val],
                      "RMSE": [rmse_val]})
    
            st.write("## Метрики качества")
            st.write(metrics)

        objects_cnt = len(df)
        avg = np.mean(df.predictions)
        median = np.median(df.predictions)
        std = np.std(df.predictions)
        q_0_25 = np.quantile(df.predictions, 0.25)
        q_0_75 = np.quantile(df.predictions, 0.75)
        stat = pd.DataFrame({"Кол-во объектов": [objects_cnt],
                  "Среднее": [avg],
                  "Медиана": [median],
                  "Стандартное отклонение": [std],
                  "Квантиль 25%": [q_0_25],
                  "Квантиль 75%": [q_0_75]})

        st.write("## Статистика")
        st.write(stat)

        st.write("## Распределение предсказаний")
        fig = plt.figure(figsize = (12, 7))
        sns.histplot(data  = df, x = "predictions")
        plt.yticks(fontsize = 12)
        plt.xticks(fontsize = 12)
        plt.xlabel("Values", fontsize = 13)
        plt.grid()
        st.pyplot(fig)
    
        st.write("## Boxplot")
        fig_2 = plt.figure(figsize = (12, 5))
        plt.boxplot(df.predictions, widths = 0.5, orientation = "horizontal")
        plt.yticks(fontsize = 12)
        plt.xticks(fontsize = 12)
        plt.grid()
        st.pyplot(fig_2)


        if uploaded_file_new:
            df_new = pd.read_csv(uploaded_file_new)
            st.write("## Cравнение базовой и новой выборок")

            fig_3, ax = plt.subplots(2, 1, figsize=(9, 7))
            
            ax[0].hist(data = df, x = "predictions")
            ax[0].set_ylabel("Count", fontsize = 11)
            ax[0].grid()
            ax[0].set_title("Базовая выборка", fontsize = 12)
            
            ax[1].hist(data = df_new, x = "predictions")
            ax[1].set_ylabel("Count", fontsize = 11)
            ax[1].grid()
            ax[1].set_title("Новая выборка", fontsize = 12)
            
            fig_3.tight_layout(pad = 0.3)
            st.pyplot(fig_3)
                                                                       

if __name__ == "__main__":
    process_main_page()