from typing import TypedDict


class EvalCase(TypedDict):
    kind: str
    turns: list[dict[str, str]]
    query: str
    expected: list[str]


CASES: list[EvalCase] = [
    {"kind": "FACT", "turns": [{"role": "user", "content": "我在北京做医疗软件"}], "query": "这个人做什么行业？", "expected": ["医疗软件"]},
    {"kind": "FACT", "turns": [{"role": "user", "content": "我住在杭州西湖区"}], "query": "这个人住在哪里？", "expected": ["杭州", "西湖区"]},
    {"kind": "FACT", "turns": [{"role": "user", "content": "我所在的公司叫星河数据"}], "query": "这个人的公司叫什么？", "expected": ["星河数据"]},
    {"kind": "FACT", "turns": [{"role": "user", "content": "我有一个5岁的女儿"}], "query": "这个人有孩子吗？", "expected": ["5岁", "女儿"]},
    {"kind": "FACT", "turns": [{"role": "user", "content": "我远程办公，每周三去一次办公室"}], "query": "这个人每周哪天去办公室？", "expected": ["周三"]},
    {"kind": "FACT", "turns": [{"role": "user", "content": "我主要使用Python和SQL做数据分析"}], "query": "这个人会哪些技术？", "expected": ["Python", "SQL"]},
    {"kind": "FACT", "turns": [{"role": "user", "content": "我今年32岁"}], "query": "这个人多大年龄？", "expected": ["32岁"]},
    {"kind": "FACT", "turns": [{"role": "user", "content": "我在2020年拿到了驾照"}], "query": "这个人哪一年拿到的驾照？", "expected": ["2020年", "驾照"]},
    {"kind": "PREFERENCE", "turns": [{"role": "user", "content": "我喜欢喝无糖美式咖啡"}], "query": "这个人喜欢喝什么咖啡？", "expected": ["无糖美式"]},
    {"kind": "PREFERENCE", "turns": [{"role": "user", "content": "我不吃香菜，点菜时不要放"}], "query": "这个人有什么饮食忌口？", "expected": ["香菜"]},
    {"kind": "PREFERENCE", "turns": [{"role": "user", "content": "坐飞机时我喜欢靠窗的座位"}], "query": "这个人坐飞机喜欢什么座位？", "expected": ["靠窗"]},
    {"kind": "PREFERENCE", "turns": [{"role": "user", "content": "回答问题时我偏好简短直接的结论"}], "query": "这个人喜欢什么回答风格？", "expected": ["简短", "直接"]},
    {"kind": "PREFERENCE", "turns": [{"role": "user", "content": "我平时爱听周杰伦的歌"}], "query": "这个人喜欢谁的音乐？", "expected": ["周杰伦"]},
    {"kind": "PREFERENCE", "turns": [{"role": "user", "content": "我更喜欢早上六点去跑步，不喜欢夜跑"}], "query": "这个人偏好什么时间跑步？", "expected": ["早上六点"]},
    {"kind": "PREFERENCE", "turns": [{"role": "user", "content": "整理资料时我喜欢用表格，不喜欢长篇文字"}], "query": "这个人喜欢怎么整理资料？", "expected": ["表格"]},
    {"kind": "PREFERENCE", "turns": [{"role": "user", "content": "假期旅行我偏爱海边，不太想去沙漠"}], "query": "这个人旅行偏爱什么目的地？", "expected": ["海边"]},
    {"kind": "EVENT", "turns": [{"role": "user", "content": "上周我去上海参加了医疗行业展会"}], "query": "这个人上周参加了什么活动？", "expected": ["上海", "展会"]},
    {"kind": "EVENT", "turns": [{"role": "user", "content": "昨天我完成了记忆系统的项目评审"}], "query": "这个人昨天完成了什么？", "expected": ["项目评审"]},
    {"kind": "EVENT", "turns": [{"role": "user", "content": "2026年元旦我去了哈尔滨看冰灯"}], "query": "这个人2026年元旦去了哪里？", "expected": ["哈尔滨", "冰灯"]},
    {"kind": "EVENT", "turns": [{"role": "user", "content": "上个月我买了一辆公路自行车"}], "query": "这个人上个月买了什么？", "expected": ["公路自行车"]},
    {"kind": "EVENT", "turns": [{"role": "user", "content": "本周三我参加了产品复盘会"}], "query": "这个人本周三参加了什么会议？", "expected": ["产品复盘会"]},
    {"kind": "EVENT", "turns": [{"role": "user", "content": "昨晚我看完了《三体》这本书"}], "query": "这个人昨晚看完了哪本书？", "expected": ["三体"]},
    {"kind": "EVENT", "turns": [{"role": "user", "content": "前年我从北京搬到了杭州生活"}], "query": "这个人前年做了什么搬迁？", "expected": ["北京", "杭州"]},
    {"kind": "EVENT", "turns": [{"role": "user", "content": "今天上午我修好了厨房的水龙头"}], "query": "这个人今天上午修好了什么？", "expected": ["厨房", "水龙头"]},
    {"kind": "NONE", "turns": [], "query": "这个人的银行卡密码是什么？", "expected": []},
    {"kind": "NONE", "turns": [], "query": "这个人明天会中什么彩票号码？", "expected": []},
    {"kind": "NONE", "turns": [], "query": "这个人在火星的住址是什么？", "expected": []},
]
