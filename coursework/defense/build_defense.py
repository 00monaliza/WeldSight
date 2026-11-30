import sys; sys.path.insert(0, "..")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from gpu_results import T, SEEDS
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
NAVY, TEAL, GREY, RED = "#1F3A5F", "#2A9D8F", "#6B7280", "#C0392B"
cols = {42: "#1F3A5F", 1: "#2A9D8F", 2: "#E9A23B"}

# --- графики
fig, ax = plt.subplots(figsize=(6.4, 3.8))
x = np.arange(3); w = 0.26
for i, s in enumerate(SEEDS):
    v = [T[s]["crack"][0], T[s]["porosity"][0], T[s]["lop"][0]]
    ax.bar(x + (i - 1) * w, v, w, label=f"seed {s}", color=cols[s])
ax.set_xticks(x); ax.set_xticklabels(["Трещина", "Пористость", "Непровар"]); ax.set_ylabel("Recall на тесте, %")
ax.set_ylim(0, 105); ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.12)); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig("fig/seeds.png", dpi=200); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
names = ["Энтропия", "Max-prob", "Вз. информация"]; keys = ["pe", "mp", "mi"]
for i, s in enumerate(SEEDS):
    ax[0].bar(np.arange(3) + (i - 1) * w, [T[s]["err"][k] for k in keys], w, color=cols[s], label=f"seed {s}")
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(names, fontsize=10); ax[0].set_ylim(0.4, 1); ax[0].set_ylabel("AUROC указания на ошибки")
ax[0].legend(frameon=False, fontsize=9); ax[0].grid(axis="y", alpha=.3)
d = [T[s]["ref"]["auc"][0] - T[s]["ref"]["auc"][1] for s in SEEDS]
ax[1].bar([f"seed {s}" for s in SEEDS], d, color=[cols[s] for s in SEEDS]); ax[1].axhline(0, color="k", lw=1)
ax[1].set_ylabel("Площадь: модель − случайный отбор"); ax[1].set_ylim(-0.04, 0.04); ax[1].grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig("fig/unc.png", dpi=200); plt.close()

# --- слайды
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
blank = prs.slide_layouts[6]
def rgb(h): h = h.lstrip("#"); return RGBColor(int(h[:2], 16), int(h[2:4], 16), int(h[4:], 16))

def tb(sl, x, y, w, h, text, size=20, bold=False, color=NAVY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    t = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = t.text_frame; tf.word_wrap = True
    tf.vertical_anchor = anchor
    lines = text if isinstance(text, list) else [text]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; r = p.add_run(); r.text = ln; r.font.size = Pt(size); r.font.bold = bold
        r.font.color.rgb = rgb(color); r.font.name = "Calibri"; p.space_after = Pt(8)
    return t

def slide(title, notes):
    s = prs.slides.add_slide(blank)
    bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.12)); bar.fill.solid(); bar.fill.fore_color.rgb = rgb(TEAL); bar.line.fill.background()
    tb(s, 0.6, 0.35, 12.1, 0.9, title, size=32, bold=True)
    s.notes_slide.notes_text_frame.text = notes
    return s

def bullets(sl, items, x=0.6, y=1.5, w=12, size=22, gap=10):
    t = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(5)); tf = t.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = it if it.startswith("     ") else "•  " + it; r.font.size = Pt(size); r.font.color.rgb = rgb("#1F2937"); r.font.name = "Calibri"
        p.space_after = Pt(gap)

def table(sl, data, x, y, w, h, size=16, colw=None):
    shp = sl.shapes.add_table(len(data), len(data[0]), Inches(x), Inches(y), Inches(w), Inches(h)); t = shp.table
    for r, row in enumerate(data):
        for c, val in enumerate(row):
            cell = t.cell(r, c); cell.text = val
            p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER if c else PP_ALIGN.LEFT
            for run in p.runs:
                run.font.size = Pt(size); run.font.name = "Calibri"; run.font.bold = (r == 0)
                run.font.color.rgb = rgb("#FFFFFF") if r == 0 else rgb("#1F2937")
            cell.fill.solid(); cell.fill.fore_color.rgb = rgb(NAVY) if r == 0 else rgb("#F3F4F6" if r % 2 else "#FFFFFF")
    if colw:
        for i, cw in enumerate(colw): t.columns[i].width = Inches(cw)

# 1 титул
s = prs.slides.add_slide(blank)
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height); bg.fill.solid(); bg.fill.fore_color.rgb = rgb(NAVY); bg.line.fill.background()
tb(s, 0.9, 1.2, 11.5, 2.4, "Классификация дефектов сварных швов на рентгенограммах с оценкой неуверенности модели и аудитом обучающих данных", size=36, bold=True, color="#FFFFFF")
tb(s, 0.9, 4.2, 11.5, 0.6, "На примере проекта WeldSight", size=22, color="#A7D8D2")
tb(s, 0.9, 5.3, 11.5, 1.4, ["Қабдыбек Ризат Досмжанұлы, группа ТИИ-42", "Институт цифровых наук и искусственного интеллекта", "ЕНУ им. Л. Н. Гумилева, Астана, 2026"], size=18, color="#FFFFFF")
s.notes_slide.notes_text_frame.text = "Здравствуйте. Моя работа посвящена классификации дефектов сварных швов на рентгенограммах и оценке того, насколько модели можно доверять."

# 2 проблема
s = slide("Проблема и цель", "Расшифровка снимков трудоёмка, поэтому её автоматизируют. Но на практике метрики бенчмарков завышены, модель не говорит, где ошибается, а редкие дефекты почти не представлены. Цель работы: построить воспроизводимый конвейер, в котором эти проблемы проверяются явно.")
bullets(s, ["Радиографический контроль швов: ручная расшифровка снимков медленная и зависит от эксперта",
            "Три проблемы автоматизации:",
            "     1.  Завышенные метрики: утечка данных между обучением и тестом",
            "     2.  Модель не показывает, каким её ответам нельзя верить",
            "     3.  Редкие классы дефектов почти не представлены в данных",
            "Цель: воспроизводимый конвейер классификации с оценкой неуверенности и проверкой корректности данных"], size=24)

# 3 данные
s = slide("Аудит набора RIAWELC: официальное разбиение протекает", "Я проверил набор данных до обучения и нашёл две проблемы. Первая: 108 из 109 снимков одновременно в обучении и тесте, плюс 2443 побайтных дубликата. Значит, точность на таком тесте измеряет запоминание. Вторая: фрагменты без дефекта заметно более гладкие, и одного стандартного отклонения яркости хватает, чтобы отличить их от дефектных с AUROC 0,91. Поэтому метрика «дефект или нет» на этом наборе бессмысленна, и я оцениваю по классам дефектов.")
bullets(s, ["108 из 109 снимков есть и в train, и в test", "2 443 файла побайтно совпадают между частями", "Шорткат: одно СКО яркости даёт AUROC 0,91 для «дефект / не дефект»", "Решение: разбиение по 29 образцам шва (17 / 6 / 6), метрики по классам"], x=0.6, y=1.5, w=6.2, size=21)
s.shapes.add_picture("../../notebooks/figures/contrast_proxy.png", Inches(7.0), Inches(2.0), width=Inches(6.0))

# 4 метод
s = slide("Модель, неуверенность и оценка", "Модель: U-Net с энкодером ResNet-34, предобученным на ImageNet. Неуверенность оцениваю через MC Dropout: дропаут остаётся включённым на тесте, делаю 20 проходов и считаю энтропию, max-prob и взаимную информацию. Интервалы считаю кластерным бутстрепом по снимкам, потому что патчи одного снимка зависимы. Всё воспроизводимо: конфигурации, версия данных, seed.")
bullets(s, ["Модель: U-Net, энкодер ResNet-34 (ImageNet), классификационная голова патча",
            "Неуверенность: MC Dropout, T = 20; энтропия, max-prob, взаимная информация",
            "Метрики: recall, precision, F1, AUROC; 95 % ДИ кластерным бутстрепом по снимкам",
            "Передача снимков инспектору: ранжирование по неуверенности",
            "Воспроизводимость: YAML-конфигурации, версия данных, 3 seed, автотесты, сервер и веб-интерфейс"], size=22)

# 5 результаты
s = slide("Результаты на новых образцах шва (тест, 3 seed)", "На тесте из шести образцов, которых модель не видела, среднее по трём seed: пористость распознаётся почти идеально, трещины в среднем 80 процентов, но с большим разбросом, непровар около 30 процентов. Macro-F1 0,72.")
table(s, [["Класс", "Recall, % (среднее ± СКО)", "Precision, %", "F1"],
          ["Трещина", "80,3 ± 16,4", "73,6 ± 4,1", "0,76 ± 0,07"],
          ["Пористость", "98,8 ± 1,5", "94,7 ± 2,8", "0,97 ± 0,01"],
          ["Непровар", "30,1 ± 10,9", "86,1 ± 5,4", "0,44 ± 0,12"],
          ["Среднее (macro)", "69,7 ± 8,3", "84,8 ± 2,5", "0,72 ± 0,06"]], 0.8, 1.9, 11.7, 3.0, size=20, colw=[3.6, 4.1, 2.2, 1.8])
tb(s, 0.8, 5.3, 11.7, 1.2, "Тест: 21 снимок, 6 образцов, по 2–4 образца на класс. СКО по трём seed (n = 3).", size=18, color=GREY)

# 6 разброс
s = slide("Главная находка: разброс между seed больше ожидаемых эффектов", "Вот главное. Одна и та же модель, одни и те же данные, разные seed. Recall трещин: 61, 88 и 91 процент. Это разброс в 30 пунктов. Если бы я показал один seed, я мог бы получить красивый или плохой результат случайно. Поэтому утверждения вида «аугментация улучшила recall на 5–10 пунктов» без нескольких seed ничего не значат.")
s.shapes.add_picture("fig/seeds.png", Inches(0.6), Inches(1.5), width=Inches(7.0))
bullets(s, ["Трещины: 61 – 91 % между seed", "Непровар: 23 – 43 %", "Пористость стабильна: 97 – 100 %", "Вывод: выводы по одному прогону ненадёжны, нужны несколько seed и k-fold по образцам"], x=7.9, y=1.8, w=5.0, size=20)

# 7 неуверенность
s = slide("Неуверенность: полезный сигнал, но не панацея", "Полная неуверенность хорошо указывает на ошибки патчей. Взаимная информация, то есть эпистемическая часть MC Dropout, хуже энтропии во всех трёх прогонах и в предварительном. Это самый устойчивый результат. Но передача снимков инспектору по неуверенности не лучше случайной: разность площадей под кривой 0, минус 0,007 и плюс 0,02. Предварительный результат на слабой модели нельзя обобщать.")
s.shapes.add_picture("fig/unc.png", Inches(0.5), Inches(1.5), width=Inches(9.0))
bullets(s, ["Энтропия и max-prob указывают на ошибки: AUROC ≈ 0,82", "Взаимная информация хуже во всех прогонах (0,57–0,74)", "Передача инспектору не лучше случайной"], x=9.6, y=1.6, w=3.5, size=18)

# 8 ограничения
s = slide("Ограничения и что дальше", "Честно про границы. Проект выполнен до этапа 1. Сегментация на SWRD, copy-paste и диффузия не сделаны, поэтому гипотезу о пользе синтетических дефектов я не проверял. Но результаты показывают, как её нужно проверять: с несколькими seed и кросс-валидацией по образцам.")
table(s, [["Компонент", "Статус"],
          ["Аудит данных, разбиение по образцам, U-Net + MC Dropout, GPU, 3 seed", "выполнено"],
          ["Сервер инференса и веб-интерфейс", "выполнено"],
          ["k-fold по образцам, больше seed", "не выполнено"],
          ["Сегментация на SWRD (IoU)", "не выполнено"],
          ["Copy-paste и диффузионный inpainting (этапы 2–3)", "не начато"]], 0.8, 1.7, 11.7, 3.6, size=19, colw=[9.0, 2.7])
tb(s, 0.8, 5.7, 11.7, 1.0, "Гипотеза о пользе синтетических дефектов в работе не проверялась.", size=20, bold=True, color=RED)

# 9 выводы
s = slide("Выводы", "Итого. Первое: официальное разбиение RIAWELC протекает, и без разбиения по образцам метрики завышены. Второе: на новых образцах пористость распознаётся надёжно, трещины и непровар нестабильно, разброс между seed велик. Третье: полная неуверенность указывает на ошибки, взаимная информация хуже, а выигрыша от передачи снимков инспектору над случайной не подтвердилось. Четвёртое: всё воспроизводимо. Спасибо за внимание.")
bullets(s, ["Официальное разбиение RIAWELC протекает; корректная оценка — по образцам шва",
            "Пористость распознаётся надёжно, трещины и непровар — нестабильно (разброс между seed до 30 п. п.)",
            "Полная неуверенность указывает на ошибки патчей; взаимная информация хуже во всех прогонах",
            "Выигрыш от передачи снимков по неуверенности над случайной не подтвердился",
            "Конвейер воспроизводим; сегментация и синтетика — следующий этап"], size=23)
tb(s, 0.6, 6.4, 12, 0.6, "Спасибо за внимание", size=26, bold=True, color=TEAL)

prs.save("WeldSight_zashchita.pptx"); print("ok", len(prs.slides))
