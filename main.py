import pandas as pd
import numpy as np
import math
from scipy.stats import t, chi2
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

file_path = 'text_sent_3.txt'
target_word = 'statistical'

print("=" * 60)
print("ЭТАП 1: ПОДСЧЕТ БИГРАММ")
print("=" * 60)

# Сначала подсчитаем общее количество биграмм ОДИН РАЗ
total_bigrams = 0
with open(file_path, 'r', encoding='utf-8') as file:
    for line in file:
        words = line.split()
        if len(words) > 1:
            total_bigrams += len(words) - 1

print(f"Общее количество биграмм в тексте: {total_bigrams}")

# Теперь собираем данные о биграммах с целевым словом
target_word_count = 0
data = {'bigramma': [], 'O11': [], 'O12': [], 'O21': [], 'O22': []}

with open(file_path, 'r', encoding='utf-8') as file:
    for line in file:
        words = line.split()
        for i in range(1, len(words)):
            if words[i - 1] == target_word:
                target_word_count += 1
                bigram = f"{target_word} {words[i]}"
                if bigram in data['bigramma']:
                    index = data['bigramma'].index(bigram)
                    data['O11'][index] += 1
                else:
                    data['bigramma'].append(bigram)
                    data['O11'].append(1)
                    # Временно заполняем нулями, пересчитаем ниже
                    data['O12'].append(0)
                    data['O21'].append(0)
                    data['O22'].append(0)

print(f"Количество биграмм с целевым словом '{target_word}': {target_word_count}")
print(f"Количество уникальных биграмм с '{target_word}': {len(data['bigramma'])}")

# Пересчитываем O12, O21, O22 для всех биграмм с актуальными значениями
print("Пересчет O12, O21, O22...")
for i in range(len(data['bigramma'])):
    O11 = data['O11'][i]
    O12 = target_word_count - O11

    # Для O21 нужно посчитать, сколько раз второе слово встречается с другими первыми словами
    second_word = data['bigramma'][i].split()[1]
    O21 = 0
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            words = line.split()
            for j in range(1, len(words)):
                if words[j - 1] != target_word and words[j] == second_word:
                    O21 += 1

    O22 = total_bigrams - O11 - O12 - O21
    data['O12'][i] = O12
    data['O21'][i] = O21
    data['O22'][i] = O22

# Создаем основную таблицу
tab = pd.DataFrame(data)
print(f"Итоговый размер таблицы: {len(tab)} строк")

# Сохраняем исходную таблицу
tab.to_csv('bi_tab.csv', sep=';', index=True, encoding='utf-8')
print("Таблица bi_tab.csv сохранена")

# 2. Проранжировать биграммы по частоте встречаемости. Сделать предварительные выводы о возможных коллокациях.
print("\n" + "=" * 60)
print("ЭТАП 2: РАНЖИРОВАНИЕ ПО ЧАСТОТЕ")
print("=" * 60)

tab_sorted = tab.sort_values(by='O11', ascending=False)
tab_sorted.to_csv('bi_tab_sorted.csv', sep=';', index=True, encoding='utf-8')

print("Топ-10 самых частых биграмм:")
for i, row in tab_sorted.head(10).iterrows():
    print(f"  {row['bigramma']}: {row['O11']}")

print("\nПредварительные выводы о возможных коллокациях:")
print(f"Самые частотные биграммы со словом '{target_word}' могут быть устойчивыми сочетаниями.")
print("В научных и технических текстах 'statistical' часто сочетается с терминами статистики, машинного обучения и теории вероятностей.")

# 3. Проранжировать биграммы, отобранные в п. 2, в соответствие с критериями: t-test и Хи-квадрат Пирсона
print("\n" + "=" * 60)
print("ЭТАП 3: СТАТИСТИЧЕСКИЕ КРИТЕРИИ")
print("=" * 60)

# Извлекаем вторые слова для расчетов
word2_all = []
for bi in tab['bigramma']:
    word2_all.append(bi.split()[1])

t_test = []
chi2_test = []

# Критические значения для t-test для разных уровней значимости
t_critical_values = {
    0.05: t.ppf(1 - 0.05 / 2, total_bigrams - 1),
    0.01: t.ppf(1 - 0.01 / 2, total_bigrams - 1),
    0.001: t.ppf(1 - 0.001 / 2, total_bigrams - 1)
}

# Критические значения для хи-квадрат Пирсона (распределение хи-квадрат с 1 степенью свободы)
chi2_critical_values = {
    0.05: 3.841,
    0.01: 6.635,
    0.001: 10.828
}

print("Критические значения для t-test:")
for alpha, crit_val in t_critical_values.items():
    print(f"  α = {alpha}: {crit_val:.4f}")

print("Критические значения для хи-квадрат Пирсона:")  # ИЗМЕНЕНО
for alpha, crit_val in chi2_critical_values.items():
    print(f"  α = {alpha}: {crit_val:.4f}")

print("\nРасчет статистик для каждой биграммы...")
for j in range(len(tab)):
    O = np.zeros((2, 2))

    # Заполняем таблицу сопряженности
    O[0][0] = tab['O11'].iloc[j]  # sta + word2
    O[0][1] = tab['O12'].iloc[j]  # statistical + другие слова
    O[1][0] = tab['O21'].iloc[j]  # другие слова + word2
    O[1][1] = tab['O22'].iloc[j]  # другие слова + другие слова

    N = total_bigrams

    # Расчет t-test (ОСТАВЛЯЕМ БЕЗ ИЗМЕНЕНИЙ)
    x_hat = O[0][0] / N if N > 0 else 0
    mu = ((O[0][0] + O[0][1]) * (O[0][0] + O[1][0])) / (N * N) if N > 0 else 0
    s2 = x_hat * (1 - x_hat) if x_hat > 0 else 0

    if s2 > 0 and N > 0:
        t_stat = (x_hat - mu) / math.sqrt(s2 / N)
    else:
        t_stat = 0
    t_test.append(t_stat)

    # РАСЧЕТ ХИ-КВАДРАТ ПИРСОНА (ИЗМЕНЕНО: вместо LHR)
    E = np.zeros((2, 2))
    for i in range(2):
        for k in range(2):
            E[i][k] = (np.sum(O[i, :]) * np.sum(O[:, k])) / N if N > 0 else 0

    chi2_val = 0
    for i in range(2):
        for k in range(2):
            if E[i][k] > 0:  # Избегаем деления на 0
                chi2_val += ((O[i][k] - E[i][k]) ** 2) / E[i][k]
    
    chi2_test.append(chi2_val)

# Создаем таблицы с результатами
new_tab1 = tab.copy()
new_tab2 = tab.copy()

new_tab1['t_stat'] = t_test
new_tab1 = new_tab1.sort_values(by='t_stat', ascending=False)

new_tab2['chi2'] = chi2_test  # ИЗМЕНЕНО: было 'LHR'
new_tab2 = new_tab2.sort_values(by='chi2', ascending=False)

# Анализ статистической значимости
print("\n" + "=" * 60)
print("АНАЛИЗ СТАТИСТИЧЕСКОЙ ЗНАЧИМОСТИ")
print("=" * 60)

# Анализ для t-test
print("\nСТАТИСТИЧЕСКАЯ ЗНАЧИМОСТЬ ПО КРИТЕРИЮ T-TEST:")
for alpha, critical_value in t_critical_values.items():
    significant_count = sum(1 for val in t_test if abs(val) > critical_value)
    percentage = (significant_count / len(t_test)) * 100
    print(f"Уровень значимости α = {alpha}:")
    print(f"  Критическое значение: {critical_value:.4f}")
    print(f"  Статистически значимых биграмм: {significant_count}/{len(t_test)} ({percentage:.1f}%)")

# Анализ для хи-квадрат Пирсона
print("\nСТАТИСТИЧЕСКАЯ ЗНАЧИМОСТЬ ПО КРИТЕРИЮ ХИ-КВАДРАТ ПИРСОНА:")  # ИЗМЕНЕНО
for alpha, critical_value in chi2_critical_values.items():
    significant_count = sum(1 for val in chi2_test if val > critical_value)
    percentage = (significant_count / len(chi2_test)) * 100
    print(f"Уровень значимости α = {alpha}:")
    print(f"  Критическое значение: {critical_value}")
    print(f"  Статистически значимых биграмм: {significant_count}/{len(chi2_test)} ({percentage:.1f}%)")

# Добавляем информацию о значимости в таблицы
for alpha, critical_value in t_critical_values.items():
    new_tab1[f't_significant_{alpha}'] = abs(new_tab1['t_stat']) > critical_value

for alpha, critical_value in chi2_critical_values.items():  # ИЗМЕНЕНО
    new_tab2[f'chi2_significant_{alpha}'] = new_tab2['chi2'] > critical_value

# Сохраняем обновленные таблицы
new_tab1.to_csv('t_stat_matrix_with_significance.csv', sep=';', index=True, encoding='utf-8')
new_tab2.to_csv('chi2_stat_matrix_with_significance.csv', sep=';', index=True, encoding='utf-8')  # ИЗМЕНЕНО

# Выводим топ-5 статистически значимых биграмм для каждого критерия
print("\nТОП-5 СТАТИСТИЧЕСКИ ЗНАЧИМЫХ БИГРАММ (α = 0.001):")
print("\nПо критерию t-test:")
t_significant = new_tab1[new_tab1['t_significant_0.001']].head()
for idx, row in t_significant.iterrows():
    print(f"  {row['bigramma']}: t = {row['t_stat']:.2f}")

print("\nПо критерию хи-квадрат Пирсона:")  # ИЗМЕНЕНО
chi2_significant = new_tab2[new_tab2['chi2_significant_0.001']].head()
for idx, row in chi2_significant.iterrows():
    print(f"  {row['bigramma']}: χ² = {row['chi2']:.2f}")

# Анализ пересечения значимых биграмм
print("\nАНАЛИЗ ПЕРЕСЕЧЕНИЯ ЗНАЧИМЫХ БИГРАММ:")
t_significant_set = set(new_tab1[new_tab1['t_significant_0.001']]['bigramma'])
chi2_significant_set = set(new_tab2[new_tab2['chi2_significant_0.001']]['bigramma'])  # ИЗМЕНЕНО
common_significant = t_significant_set & chi2_significant_set  # ИЗМЕНЕНО

print(f"Биграмм значимых по обоим критериям (α = 0.001): {len(common_significant)}")
if common_significant:
    print("Общие значимые биграммы:")
    for bigram in common_significant:
        print(f"  - {bigram}")

# 4. Для анализируемых биграмм задать истинные значения переменной класса:
# 1 – биграмма является коллокацией (устойчивым словосочетанием), 0 – иначе.
print("\n" + "=" * 60)
print("ЭТАП 4: РАЗМЕТКА ДАННЫХ ДЛЯ КЛАССИФИКАЦИИ")
print("=" * 60)

print("На основе знаний научной области можно выделить следующие устойчивые выражения со словом 'statistical':")  # ИЗМЕНЕНО
# Обновляем список известных коллокаций для слова 'statistical'
known_collocations = [
    'statistical variable',      # случайная величина
    'statistical variables',     # случайные величины
    'statistical forest',        # случайный лес
    'statistical forests',       # случайные леса
    'statistical process',       # случайный процесс
    'statistical sample',        # случайная выборка
    'statistical access',        # произвольный доступ
    'statistical number',        # случайное число
    'statistical numbers',       # случайные числа
    'statistical seed',          # случайное начальное значение
    'statistical effect',        # случайный эффект
    'statistical effects',       # случайные эффекты
    'statistical walk',          # случайное блуждание
    'statistical permutation',   # случайная перестановка
    'statistical vector'         # случайный вектор
]

for collocation in known_collocations:
    print(f"  - {collocation}")

# Создаем метки на основе известных коллокаций
y_true = []
found_collocations = []

for bigram in tab['bigramma']:
    if bigram in known_collocations:
        y_true.append(1)
        found_collocations.append(bigram)
    else:
        y_true.append(0)

y_true = np.array(y_true)

print(f"\nРазмер y_true: {len(y_true)}")
print(f"Количество коллокаций (1): {np.sum(y_true)}")
print(f"Количество не-коллокаций (0): {len(y_true) - np.sum(y_true)}")

# Выводим найденные коллокации
print("\nОбнаруженные коллокации в данных:")
for bigram in found_collocations:
    freq = tab[tab['bigramma'] == bigram]['O11'].values[0]
    print(f"  - {bigram} (частота: {freq})")

# Если коллокаций не найдено, используем топ-10 по частоте
if np.sum(y_true) == 0:
    print("\n⚠Коллокации не найдены! Используем топ-10 самых частых биграмм как коллокации.")
    top_bigrams = tab.nlargest(10, 'O11')['bigramma'].tolist()
    y_true = []
    for bigram in tab['bigramma']:
        if bigram in top_bigrams:
            y_true.append(1)
        else:
            y_true.append(0)
    y_true = np.array(y_true)
    print(f"Теперь количество коллокаций (1): {np.sum(y_true)}")

# 5. Построить ROC-кривые для оценки качества классификации биграмм как коллокаций/не коллокаций
print("\n" + "=" * 60)
print("ЭТАП 5: ПОСТРОЕНИЕ ROC-КРИВЫХ")
print("=" * 60)

# ПОДГОТОВКА ДАННЫХ С ПРОВЕРКАМИ
print("ПОДГОТОВКА ДАННЫХ ДЛЯ ROC-АНАЛИЗА:")

# Создаем единый DataFrame для гарантии соответствия данных
roc_data = pd.DataFrame({
    'bigramma': tab['bigramma'],
    'y_true': y_true,
    'y_score_t': t_test,
    'y_score_chi2': chi2_test  # ИЗМЕНЕНО: было 'y_score_LHR'
})

# Удаляем строки с NaN значениями
initial_size = len(roc_data)
roc_data_clean = roc_data.dropna()
final_size = len(roc_data_clean)

print(f"Исходный размер данных: {initial_size}")
print(f"Размер после очистки от NaN: {final_size}")
print(f"Удалено строк: {initial_size - final_size}")

if final_size == 0:
    print("ОШИБКА: Нет данных для построения ROC-кривых!")
    exit()

print(f"Коллокаций в данных: {np.sum(roc_data_clean['y_true'])}")
print(f"Не-коллокаций в данных: {len(roc_data_clean) - np.sum(roc_data_clean['y_true'])}")

# Извлекаем очищенные данные
y_true_clean = roc_data_clean['y_true'].values
y_score_t_clean = roc_data_clean['y_score_t'].values
y_score_chi2_clean = roc_data_clean['y_score_chi2'].values  # ИЗМЕНЕНО

print("Все массивы синхронизированы и готовы для ROC-анализа")

# Строим ROC-кривые
print("Построение ROC-кривых...")
fpr_t, tpr_t, thresholds_t = roc_curve(y_true_clean, y_score_t_clean)
roc_auc_t = auc(fpr_t, tpr_t)

fpr_chi2, tpr_chi2, thresholds_chi2 = roc_curve(y_true_clean, y_score_chi2_clean)  # ИЗМЕНЕНО
roc_auc_chi2 = auc(fpr_chi2, tpr_chi2)  # ИЗМЕНЕНО

print("ROC-кривые построены успешно")

# Визуализация ROC-кривых
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(fpr_t, tpr_t, color='blue', lw=2, label=f'ROC curve (area = {roc_auc_t:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Случайная классификация')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve: t-test criterion')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(fpr_chi2, tpr_chi2, color='green', lw=2, label=f'ROC curve (area = {roc_auc_chi2:.3f})')  # ИЗМЕНЕНО: цвет на зеленый
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Случайная классификация')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve: Chi-square Pearson')  # ИЗМЕНЕНО
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
plt.show()

# 6. Сравнить критерии по качеству классификации на основе показателя AUC
print("\n" + "=" * 60)
print("ЭТАП 6: СРАВНЕНИЕ КРИТЕРИЕВ")
print("=" * 60)

print(f"РЕЗУЛЬТАТЫ ROC-АНАЛИЗА:")
print(f"AUC для критерия t-test: {roc_auc_t:.4f}")
print(f"AUC для критерия хи-квадрат Пирсона: {roc_auc_chi2:.4f}")  # ИЗМЕНЕНО

# Определяем лучший критерий
auc_scores = {
    't-test': roc_auc_t,
    'chi-square': roc_auc_chi2  # ИЗМЕНЕНО
}
best_criterion = max(auc_scores, key=auc_scores.get)
worst_criterion = min(auc_scores, key=auc_scores.get)

print(f"\nЛучший критерий классификации: {best_criterion} (AUC = {auc_scores[best_criterion]:.4f})")
print(f"Худший критерий классификации: {worst_criterion} (AUC = {auc_scores[worst_criterion]:.4f})")

# Интерпретация результатов
print("\n" + "=" * 60)
print("ИНТЕРПРЕТАЦИЯ РЕЗУЛЬТАТОВ")
print("=" * 60)

print("""
ИНТЕРПРЕТАЦИЯ AUC:
• AUC = 0.5 - случайный классификатор
• 0.5 < AUC < 0.7 - слабая предсказательная способность  
• 0.7 ≤ AUC < 0.8 - умеренная предсказательная способность
• 0.8 ≤ AUC < 0.9 - хорошая предсказательная способность
• AUC ≥ 0.9 - отличная предсказательная способность
""")

print("ВЫВОДЫ ПО АНАЛИЗУ:")
print("1. Оба критерия проверяют статистическую значимость ассоциации между словами")
print("2. t-test проверяет различия в вероятностях по t-распределению")
print("3. Хи-квадрат Пирсона измеряет расхождение между наблюденными и ожидаемыми частотами")
print("4. Более высокий AUC означает лучшую способность различать коллокации")
print("5. Статистическая значимость ≠ лингвистическая устойчивость")
print("6. Хи-квадрат более чувствителен к малым частотам, чем t-test")

print(f"\nФактическое количество биграмм в ROC-анализе: {final_size}")
print("Все биграммы учтены и синхронизированы")