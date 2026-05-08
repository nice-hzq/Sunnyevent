# gait_ui.py
# -*- coding: utf-8 -*-

import json
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime

# =========================
# 1. 中文名称映射
# =========================
NAME_MAP = {
    "version": "版本",
    "timestamp": "时间戳",
    "sessionDuration": "采集时长",

    "basicParameters": "基本参数",
    "turnSteps": "转身步数",
    "turnDuration": "转身时长",
    "stepWidth": "步宽",
    "cadence": "步频",
    "left": "左侧",
    "right": "右侧",
    "gaitCycle": "步态周期",
    "walkingSpeed": "步行速度",
    "walkingDistance": "步行距离",
    "totalSteps": "总步数",
    "strideTime": "跨步时间",

    "stepParameters": "步态参数",
    "stepLength": "步长",
    "stepLengthDeviation": "步长偏差",
    "strideLength": "跨步长",
    "stepTime": "步时",
    "validSteps": "有效步数",
    "footLiftHeight": "抬脚高度",

    "phaseParameters": "相位参数",
    "doubleSupportPhase": "双支撑相",
    "supportPhase": "支撑相",
    "swingPhase": "摆动相",
    "initialContact": "首次触地",
    "toeOff": "脚尖离地",

    "trunkParameters": "躯干参数",
    "lateralBending": "躯干侧弯",
    "anteriorPosteriorTilt": "躯干前后倾斜",
    "rotation": "躯干旋转",
    "trunkPelvisAngle": "躯干-骨盆角",

    "armParameters": "上肢参数",
    "swingVelocityForward": "向前摆臂速度",
    "swingVelocityBackward": "向后摆臂速度",
    "rangeOfMotion": "活动范围",
    "armHipAngle": "手臂-髋部角",

    "impactParameters": "冲击参数",
    "shankImpact": "小腿冲击",
    "footImpact": "足部冲击",

    "footParameters": "足部参数",
    "progressionAngle": "足偏角",

    "jointExtremes": "关节极值",
    "hipFlexionMax": "髋关节最大屈曲",
    "hipExtensionMax": "髋关节最大伸展",
    "kneeFlexionMax": "膝关节最大屈曲",
    "kneeExtensionMax": "膝关节最大伸展",
    "ankleFlexionMax": "踝关节最大屈曲",
    "ankleExtensionMax": "踝关节最大伸展",
}


# =========================
# 2. 单位判断
# =========================
def get_unit(path: str) -> str:
    p = path.lower()

    if "cadence" in p:
        return "steps/min"
    if "walkingspeed" in p:
        return "m/s"
    if "walkingdistance" in p:
        return "m"
    if "stepwidth" in p:
        return "m"
    if "steplength" in p:
        return "m"
    if "stridelength" in p:
        return "m"
    if "footliftheight" in p:
        return "m"
    if "duration" in p:
        return "s"
    if "time" in p:
        return "s"
    if "gaitcycle" in p:
        return "s"
    if "phase" in p:
        return "%"
    if "angle" in p:
        return "°"
    if "bending" in p:
        return "°"
    if "tilt" in p:
        return "°"
    if "rotation" in p:
        return "°"
    if "velocity" in p:
        return "°/s"
    if "steps" in p:
        return "步"

    return ""


def zh_name(key: str) -> str:
    return NAME_MAP.get(key, key)


def format_value(value):
    if value is None:
        return "--"

    if isinstance(value, float):
        return f"{value:.3f}"

    if isinstance(value, int):
        return str(value)

    if isinstance(value, dict) and len(value) == 0:
        return "暂无数据"

    return str(value)


def format_timestamp(ts):
    try:
        ts = int(ts)
        if ts > 10_000_000_000:
            ts = ts / 1000
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return str(ts)


# =========================
# 3. 主界面
# =========================
class GaitDashboard(tk.Tk):
    def __init__(self, json_data):
        super().__init__()

        self.data = self.parse_json(json_data)

        self.title("步态参数分析显示界面")
        self.geometry("1050x720")
        self.minsize(900, 600)

        self.configure(bg="#f4f6f8")

        self.style = ttk.Style()
        self.style.theme_use("clam")

        self.style.configure(
            "Treeview",
            rowheight=34,
            font=("Microsoft YaHei", 10),
            background="white",
            fieldbackground="white"
        )

        self.style.configure(
            "Treeview.Heading",
            font=("Microsoft YaHei", 10, "bold"),
            background="#e8edf3"
        )

        self.build_ui()

    def parse_json(self, json_data):
        if isinstance(json_data, str):
            return json.loads(json_data)

        if isinstance(json_data, dict):
            return json_data

        raise TypeError("json_data 必须是 dict 或 JSON 字符串")

    def build_ui(self):
        self.build_header()
        self.build_summary_cards()
        self.build_tabs()

    def build_header(self):
        header = tk.Frame(self, bg="#2f4056", height=70)
        header.pack(fill="x")

        title = tk.Label(
            header,
            text="步态参数分析结果",
            bg="#2f4056",
            fg="white",
            font=("Microsoft YaHei", 20, "bold")
        )
        title.pack(side="left", padx=25, pady=15)

        version = self.data.get("version", "--")
        timestamp = self.data.get("timestamp", "--")
        time_str = format_timestamp(timestamp)

        info = tk.Label(
            header,
            text=f"版本：{version}    时间：{time_str}",
            bg="#2f4056",
            fg="#dbe4ee",
            font=("Microsoft YaHei", 10)
        )
        info.pack(side="right", padx=25)

    def build_summary_cards(self):
        basic = self.data.get("basicParameters", {})
        step = self.data.get("stepParameters", {})
        phase = self.data.get("phaseParameters", {})

        cards_frame = tk.Frame(self, bg="#f4f6f8")
        cards_frame.pack(fill="x", padx=20, pady=15)

        summary_items = [
            ("总步数", basic.get("totalSteps", "--"), "步"),
            ("步行距离", basic.get("walkingDistance", "--"), "m"),
            ("步宽", basic.get("stepWidth", "--"), "m"),
            ("步态周期", basic.get("gaitCycle", "--"), "s"),
            ("左步频", basic.get("cadence", {}).get("left", "--"), "steps/min"),
            ("右步频", basic.get("cadence", {}).get("right", "--"), "steps/min"),
            ("左支撑相", phase.get("supportPhase", {}).get("left", "--"), "%"),
            ("右支撑相", phase.get("supportPhase", {}).get("right", "--"), "%"),
        ]

        for i, (name, value, unit) in enumerate(summary_items):
            card = tk.Frame(cards_frame, bg="white", bd=0, highlightthickness=1, highlightbackground="#d9dee5")
            card.grid(row=0, column=i, padx=6, sticky="nsew")

            cards_frame.grid_columnconfigure(i, weight=1)

            name_label = tk.Label(
                card,
                text=name,
                bg="white",
                fg="#667085",
                font=("Microsoft YaHei", 9)
            )
            name_label.pack(pady=(10, 2))

            value_label = tk.Label(
                card,
                text=format_value(value),
                bg="white",
                fg="#1f2937",
                font=("Microsoft YaHei", 16, "bold")
            )
            value_label.pack()

            unit_label = tk.Label(
                card,
                text=unit,
                bg="white",
                fg="#98a2b3",
                font=("Microsoft YaHei", 8)
            )
            unit_label.pack(pady=(0, 10))

    def build_tabs(self):
        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=20, pady=(0, 20))

        sections = [
            ("基本参数", "basicParameters"),
            ("步态参数", "stepParameters"),
            ("相位参数", "phaseParameters"),
            ("躯干参数", "trunkParameters"),
            ("上肢参数", "armParameters"),
            ("冲击参数", "impactParameters"),
            ("足部参数", "footParameters"),
            ("关节极值", "jointExtremes"),
        ]

        for tab_name, key in sections:
            frame = tk.Frame(notebook, bg="white")
            notebook.add(frame, text=tab_name)
            self.create_table_tab(frame, self.data.get(key, {}), key)

        raw_frame = tk.Frame(notebook, bg="white")
        notebook.add(raw_frame, text="原始 JSON")
        self.create_raw_json_tab(raw_frame)

    def create_table_tab(self, parent, section_data, section_key):
        columns = ("参数", "左侧", "右侧", "数值", "单位")

        tree = ttk.Treeview(parent, columns=columns, show="headings")
        tree.heading("参数", text="参数")
        tree.heading("左侧", text="左侧")
        tree.heading("右侧", text="右侧")
        tree.heading("数值", text="数值")
        tree.heading("单位", text="单位")

        tree.column("参数", width=280, anchor="w")
        tree.column("左侧", width=150, anchor="center")
        tree.column("右侧", width=150, anchor="center")
        tree.column("数值", width=150, anchor="center")
        tree.column("单位", width=100, anchor="center")

        y_scroll = ttk.Scrollbar(parent, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=y_scroll.set)

        tree.pack(side="left", fill="both", expand=True, padx=(10, 0), pady=10)
        y_scroll.pack(side="right", fill="y", padx=(0, 10), pady=10)

        self.insert_dict_to_tree(tree, section_data, section_key)

    def insert_dict_to_tree(self, tree, data, parent_path, level=0):
        if not isinstance(data, dict):
            return

        for key, value in data.items():
            full_path = f"{parent_path}.{key}"
            name = "    " * level + zh_name(key)

            if isinstance(value, dict):
                # 左右侧参数
                if "left" in value or "right" in value:
                    left_value = value.get("left", "--")
                    right_value = value.get("right", "--")
                    unit = get_unit(full_path)

                    tree.insert(
                        "",
                        "end",
                        values=(
                            name,
                            format_value(left_value),
                            format_value(right_value),
                            "",
                            unit
                        )
                    )

                # 空字典，例如 jointExtremes 里面现在是 {}
                elif len(value) == 0:
                    tree.insert(
                        "",
                        "end",
                        values=(name, "", "", "暂无数据", "")
                    )

                # 普通嵌套字典
                else:
                    tree.insert(
                        "",
                        "end",
                        values=(name, "", "", "", "")
                    )
                    self.insert_dict_to_tree(tree, value, full_path, level + 1)

            else:
                unit = get_unit(full_path)
                tree.insert(
                    "",
                    "end",
                    values=(name, "", "", format_value(value), unit)
                )

    def create_raw_json_tab(self, parent):
        text = tk.Text(
            parent,
            wrap="none",
            font=("Consolas", 10),
            bg="#fbfbfb",
            fg="#1f2937"
        )

        x_scroll = ttk.Scrollbar(parent, orient="horizontal", command=text.xview)
        y_scroll = ttk.Scrollbar(parent, orient="vertical", command=text.yview)

        text.configure(xscrollcommand=x_scroll.set, yscrollcommand=y_scroll.set)

        text.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")

        parent.grid_rowconfigure(0, weight=1)
        parent.grid_columnconfigure(0, weight=1)

        json_text = json.dumps(self.data, ensure_ascii=False, indent=2)
        text.insert("1.0", json_text)
        text.config(state="disabled")

    def update_json(self, new_json_data):
        """
        后续如果你从算法实时传入新的 JSON，可以调用这个函数刷新界面。
        """
        try:
            self.data = self.parse_json(new_json_data)

            for widget in self.winfo_children():
                widget.destroy()

            self.build_ui()

        except Exception as e:
            messagebox.showerror("JSON 更新失败", str(e))


# =========================
# 4. 对外调用函数
# =========================
def show_gait_ui(json_data):
    app = GaitDashboard(json_data)
    app.mainloop()

#
# # =========================
# # 5. 示例运行
# # =========================
# if __name__ == "__main__":
#
#     # 方法一：直接粘贴 JSON 字符串
#     JSON_TEXT = r'''
# {
#   "version": "1.0",
#   "timestamp": 1778226185241,
#   "sessionDuration": 0.0,
#   "basicParameters": {
#     "turnSteps": 0,
#     "turnDuration": 0.0,
#     "stepWidth": 1.1899223878076413,
#     "cadence": {
#       "left": 98.09264305177112,
#       "right": 82.41758241758242
#     },
#     "gaitCycle": 1.331,
#     "walkingSpeed": {
#       "left": 1.6133130786023364,
#       "right": 1.7385403826644228
#     },
#     "walkingDistance": 6.120148751033396,
#     "totalSteps": 12,
#     "strideTime": {
#       "left": 1.3319999999999999,
#       "right": 1.33
#     }
#   },
#   "stepParameters": {
#     "stepLength": {
#       "left": 0.9750559440742668,
#       "right": 1.0649936396035318
#     },
#     "stepLengthDeviation": 0.08993769552926506,
#     "strideLength": 1.0484610135922088,
#     "stepTime": {
#       "left": 0.6116666666666667,
#       "right": 0.728
#     },
#     "validSteps": {
#       "left": 6,
#       "right": 6
#     },
#     "footLiftHeight": {
#       "left": 0.12263699431473281,
#       "right": 0.1940865002562303
#     }
#   },
#   "phaseParameters": {
#     "doubleSupportPhase": 20.819277740528896,
#     "supportPhase": {
#       "left": 61.70714361551506,
#       "right": 61.292938151235965
#     },
#     "swingPhase": {
#       "left": 38.29285638448495,
#       "right": 38.707061848764035
#     },
#     "initialContact": {
#       "left": 0.0,
#       "right": 0.0
#     },
#     "toeOff": {
#       "left": 0.0,
#       "right": 0.0
#     }
#   },
#   "trunkParameters": {
#     "lateralBending": {
#       "left": 0.0,
#       "right": 0.0
#     },
#     "anteriorPosteriorTilt": {
#       "left": 0.0,
#       "right": 0.0
#     },
#     "rotation": {
#       "left": 0.0,
#       "right": 0.0
#     },
#     "trunkPelvisAngle": 0.0
#   },
#   "armParameters": {
#     "swingVelocityForward": {
#       "left": 0.0,
#       "right": 0.0
#     },
#     "swingVelocityBackward": {
#       "left": 0.0,
#       "right": 0.0
#     },
#     "rangeOfMotion": {
#       "left": 0.0,
#       "right": 0.0
#     },
#     "armHipAngle": 0.0
#   },
#   "impactParameters": {
#     "shankImpact": {
#       "left": 0.0,
#       "right": 0.0
#     },
#     "footImpact": {
#       "left": 0.0,
#       "right": 0.0
#     }
#   },
#   "footParameters": {
#     "progressionAngle": {
#       "left": 0.0,
#       "right": 0.0
#     }
#   },
#   "jointExtremes": {
#     "hipFlexionMax": {},
#     "hipExtensionMax": {},
#     "kneeFlexionMax": {},
#     "kneeExtensionMax": {},
#     "ankleFlexionMax": {},
#     "ankleExtensionMax": {}
#   }
# }
# '''

    # # show_gait_ui(JSON_TEXT)
    # gait_result = build_gait_analysis_result(
    #     fusion_result=fusion_result,
    #     metrics=metrics,
    #     session_duration=0.0
    # )
    #
    # show_gait_ui(gait_result)