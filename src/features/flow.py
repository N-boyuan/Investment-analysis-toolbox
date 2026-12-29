"""交易日窗口内的分单净额，单位与输入一致。"""


def net_by_sessions(rows, sessions, fields, windows=(1, 5, 20)):
    """各窗口独立累加。任一天缺记录时，受影响的窗口为空，避免把缺失当成净额零。"""
    totals = {}
    for window in windows:
        dates = sessions[-window:]
        totals[window] = ({k:sum(rows[d][k] for d in dates) for k in fields}
                          if len(dates)==window and all(d in rows for d in dates) else None)
    return totals
