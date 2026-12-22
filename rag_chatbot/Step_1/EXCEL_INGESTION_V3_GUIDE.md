# Step 1 (v3): Excel Ingestion, Step by Step

Version 3, Step 1. We read the **Excel files** of the dataset, safely.

---

## 0. Where are we?

| Version | What Step 1 reads | Output file |
|---|---|---|
| v1 | PDF text | `pages.jsonl` |
| v2 | PDF text + tables, Word files | `pages.jsonl`, `docx_sections.jsonl` |
| **v3** | **+ Excel rule sheets** | **`excel_sheets.jsonl`** (new) |

Your PDF and Word code stays the same. This guide only **adds** the Excel files.

**Why?** Some answers are only in Excel: the holiday list per city, tax slabs, professional tax slabs and overtime rules. Today the bot can't answer *"Is Makar Sankranti a holiday in Pune?"*.

---

## 1. What is different about Excel?

| | PDF / Word | Excel |
|---|---|---|
| Content | Sentences and some tables | **Only tables** (sheets) |
| Unit | Page / section | **Sheet** |
| Danger | None | ⚠️ **Some sheets have personal data** |

The last row is the important one. Read section 2 before you write any code.

---

## 2. First, LOOK at your data (no code yet)

Open the 3 Excel files. This is what I found:

| File | Sheet | What it has | Put in the chatbot? |
|---|---|---|---|
| `Salary_Structure.xlsx` | `Assumptions` | Basic %, HRA %, variable pay % | ✅ Rule |
| | `Grades` | Salary range of each grade | ✅ Rule |
| | `PT_Slabs` | Professional tax per state | ✅ Rule |
| | `Tax_Slabs` | Income tax slabs | ✅ Rule |
| | `Employee_Register` | **Name, salary of 589 employees** | ❌ **Personal data** |
| | `Structure_Comparison` | Example salary calculations | ❌ Not a rule |
| | `README` | About the file | ❌ Not needed |
| `Holiday_and_Overtime_Policy.xlsx` | `Holiday_Calendar` | Holidays per city | ✅ Rule |
| | `Optional_Holidays` | Optional holidays | ✅ Rule |
| | `Holiday_Summary` | Holidays per year | ✅ Rule |
| | `OT_Rules` | Overtime rules | ✅ Rule |
| | `OT_Register`, `OT_Quarterly`, `Comp_Off_Ledger` | **Overtime of each employee** | ❌ **Personal data** |
| `Full_and_Final_Settlement.xlsx` | `Exit_Register`, `Settlement_Statement`, `Clearance_Tracker` | **Exits of each employee** | ❌ **Personal data** |
| | `Assumptions` | Rules, but **two tables stacked** in one sheet | ❌ Simple code would mix them up |

> ⚠️ **Why this matters:** if `Employee_Register` goes into the database, **any employee can ask "What is Divya's salary?"** and the bot will answer.
>
> So we use an **allow list**: we name the sheets we want. Every other sheet is skipped, even new ones added later.

> 💬 **`Grades` shows the salary range of every grade.** That is a company rule (all the data here is dummy data), so everyone may see it. In a real company, check with HR before adding salary ranges.

---

## 3. Decide what the OUTPUT should look like

**One record = one sheet.** Same shape as `docx_sections.jsonl`:

```json
{
  "text": "Rule: OT-eligible grades; 2025 (v3.0): G1-G3; 2026 (v4.0): G1-G3\nRule: Comp-off only; ...",
  "metadata": {
    "source": "Holiday_and_Overtime_Policy.xlsx",
    "category": "Attendance and Working Hours",
    "section": "OT Rules",
    "sheet": "OT_Rules"
  }
}
```

Every row becomes **one line**, in the same format as the tables in v2: `Column: value; Column: value`. So each row makes sense on its own.

---

## 4. Install the Excel library

From the `Tech_Nova_Solutions` folder:

```bash
ragenv\Scripts\python.exe -m pip install openpyxl
```

`openpyxl` reads `.xlsx` files.

---

## 5. Build it step by step

Open `rag_chatbot/Step_1/step1ingestion.ipynb` and add these cells at the end.

### Step 5.1: Find the Excel files

```python
from pathlib import Path
import openpyxl

# The notebook is in rag_chatbot/Step_1, so we go up TWO folders ("../../")
DATA_FOLDER = Path("../../TechNova_Employee_Chatbot_Dataset/TechNova_Employee_Chatbot_Dataset")

excel_files = sorted(DATA_FOLDER.rglob("*.xlsx"))
print("Excel files found:", len(excel_files))
for path in excel_files:
    print(" ", path.parent.name, "/", path.name)
```

You should see:

```
Excel files found: 3
  2_Payroll_and_Compensation / Salary_Structure.xlsx
  3_Attendance_and_Working_Hours / Holiday_and_Overtime_Policy.xlsx
  6_Resignation_and_Exit_Management / Full_and_Final_Settlement.xlsx
```

> ⚠️ **Seeing a file starting with `~$`?** Excel is open. Close it and run again.

### Step 5.2: List the sheets in each file

```python
for path in excel_files:
    workbook = openpyxl.load_workbook(path, data_only=True)
    print(path.name)
    for sheet in workbook.worksheets:
        print(f"   {sheet.title:<22} {sheet.max_row:>4} rows")
```

- `data_only=True` = give me the **result** of a formula (`50000`), not the formula (`=B2*0.5`).

You should see:

```
Salary_Structure.xlsx
   README                   20 rows
   Assumptions              18 rows
   Grades                   10 rows
   PT_Slabs                 10 rows
   Tax_Slabs                 8 rows
   Employee_Register       590 rows
   Structure_Comparison     19 rows
Holiday_and_Overtime_Policy.xlsx
   README                   21 rows
   Holiday_Calendar         32 rows
   ...
   OT_Register             901 rows
   ...
```

The big sheets (590, 901 rows) are the employee lists. Those are the ones we must **not** read.

### Step 5.3: The allow list

```python
# ONLY these sheets are read. Every other sheet is skipped (personal data).
RULE_SHEETS = {
    "Salary_Structure.xlsx": ["Assumptions", "Grades", "PT_Slabs", "Tax_Slabs"],
    "Holiday_and_Overtime_Policy.xlsx": ["Holiday_Calendar", "Optional_Holidays", "Holiday_Summary", "OT_Rules"],
}

for path in excel_files:
    workbook = openpyxl.load_workbook(path, data_only=True)
    allowed = RULE_SHEETS.get(path.name, [])          # a file not in the list -> [] -> nothing read
    for sheet in workbook.worksheets:
        mark = "✅ read" if sheet.title in allowed else "⛔ skip"
        print(f"{mark}  {path.name} / {sheet.title}")
```

You should see:

```
⛔ skip  Salary_Structure.xlsx / README
✅ read  Salary_Structure.xlsx / Assumptions
✅ read  Salary_Structure.xlsx / Grades
✅ read  Salary_Structure.xlsx / PT_Slabs
✅ read  Salary_Structure.xlsx / Tax_Slabs
⛔ skip  Salary_Structure.xlsx / Employee_Register
⛔ skip  Salary_Structure.xlsx / Structure_Comparison
...
⛔ skip  Full_and_Final_Settlement.xlsx / Exit_Register
...
```

8 sheets are read. Everything else is skipped.

### Step 5.4: Read ONE sheet

```python
path = next(DATA_FOLDER.rglob("Holiday_and_Overtime_Policy.xlsx"))
workbook = openpyxl.load_workbook(path, data_only=True)
sheet = workbook["Holiday_Calendar"]

for row in sheet.iter_rows(max_row=3, values_only=True):
    print(row)
```

You should see:

```
('Year', 'Date', 'Day', 'Holiday', 'Type', 'Ahmedabad', 'Pune', 'Bengaluru')
(2025, datetime.datetime(2025, 1, 1, 0, 0), 'Wednesday', "New Year's Day", 'Festival', 'Yes', 'Yes', 'Yes')
(2025, datetime.datetime(2025, 1, 14, 0, 0), 'Tuesday', 'Makar Sankranti / Uttarayan', 'Regional', 'Yes', 'No', 'Yes')
```

- Row 1 = **column names**.
- The other rows = data.
- **Problem:** the date looks like `datetime.datetime(2025, 1, 1, 0, 0)`. Nobody searches like that. We fix it next.

### Step 5.5: Make each cell readable

```python
from datetime import datetime


def cell_to_text(cell):
    value = cell.value
    if isinstance(value, datetime):
        return f"{value.day} {value:%B %Y}"                    # 26 January 2026
    if isinstance(value, float):
        if "%" in cell.number_format:
            return f"{value * 100:g}%"                         # 0.5 -> 50%
        return f"{value:g}" if abs(value) < 1000 else f"{value:.0f}"
    return str(value).strip()


row = list(sheet.iter_rows(min_row=2, max_row=2))[0]
print([cell_to_text(cell) for cell in row])
```

You should see:

```
['2025', '1 January 2025', 'Wednesday', "New Year's Day", 'Festival', 'Yes', 'Yes', 'Yes']
```

Three fixes:

| Excel stores | Excel shows | `cell_to_text` gives |
|---|---|---|
| `datetime(2025, 1, 1)` | 01-Jan-2025 | `1 January 2025` |
| `0.5` (cell formatted as %) | 50% | `50%` |
| `250000.0` | 250000 | `250000` |

> The `%` fix matters. In the `Assumptions` sheet, "Basic % of fixed CTC" is stored as `0.5`. Without the fix the bot would read **0.5**, not **50%**.

### Step 5.6: Turn a sheet into self-describing lines

```python
def sheet_to_lines(sheet):
    rows = list(sheet.iter_rows())
    columns = [cell.value for cell in rows[0]]                 # the first row has the column names
    lines = []
    for row in rows[1:]:
        parts = [f"{name}: {cell_to_text(cell)}"
                 for name, cell in zip(columns, row) if name and cell.value is not None]
        if parts:                                              # skip empty rows
            lines.append("; ".join(parts))
    return lines


lines = sheet_to_lines(sheet)
print("Lines:", len(lines))
for line in lines[:2]:
    print(line)
```

You should see:

```
Lines: 31
Year: 2025; Date: 1 January 2025; Day: Wednesday; Holiday: New Year's Day; Type: Festival; Ahmedabad: Yes; Pune: Yes; Bengaluru: Yes
Year: 2025; Date: 14 January 2025; Day: Tuesday; Holiday: Makar Sankranti / Uttarayan; Type: Regional; Ahmedabad: Yes; Pune: No; Bengaluru: Yes
```

Now one line answers *"Is Makar Sankranti a holiday in Pune?"* → `Pune: No`.

- `if name and cell.value is not None` skips empty cells, so you never get `Pune: None`.

### Step 5.7: Read ONE Excel file → records

```python
def read_excel(path):
    workbook = openpyxl.load_workbook(path, data_only=True)
    records = []
    for sheet_name in RULE_SHEETS.get(path.name, []):          # only allowed sheets
        records.append({
            "text": "\n".join(sheet_to_lines(workbook[sheet_name])),
            "metadata": {
                "source": path.name,
                "category": path.parent.name[2:].replace("_", " "),   # "3_Attendance_and_..." -> "Attendance and ..."
                "section": sheet_name.replace("_", " "),              # "OT_Rules" -> "OT Rules"
                "sheet": sheet_name,
            },
        })
    return records


records = read_excel(path)
print("Sheets read:", len(records))
print(records[3]["metadata"])
print(records[3]["text"][:200])
```

You should see:

```
Sheets read: 4
{'source': 'Holiday_and_Overtime_Policy.xlsx', 'category': 'Attendance and Working Hours', 'section': 'OT Rules', 'sheet': 'OT_Rules'}
Rule: OT-eligible grades; 2025 (v3.0): G1-G3; 2026 (v4.0): G1-G3
Rule: Comp-off only; 2025 (v3.0): G4; 2026 (v4.0): G4
Rule: Daily threshold (hours); 2025 (v3.0): 9; 2026 (v4.0): 9
Rule: OT multiplier
```

- `section` = the sheet name, readable. It is used in citations: `[Holiday_and_Overtime_Policy.xlsx, OT Rules]`.

### Step 5.8: Run it for ALL files and save

```python
import json

all_records = []
for path in excel_files:
    records = read_excel(path)
    print(f"{path.name:<35} -> {len(records)} sheets kept")
    all_records.extend(records)

OUTPUT_FILE = Path("output") / "excel_sheets.jsonl"
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for record in all_records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Total sheets saved:", len(all_records))
```

You should see:

```
Salary_Structure.xlsx               -> 4 sheets kept
Holiday_and_Overtime_Policy.xlsx    -> 4 sheets kept
Full_and_Final_Settlement.xlsx      -> 0 sheets kept
Total sheets saved: 8
```

Your other outputs (`pages.jsonl`, `docx_sections.jsonl`) are **not touched**.

---

## 6. Always CHECK the output

Two checks: is everything there, and is **no personal data** there?

```python
import re

with open("output/excel_sheets.jsonl", encoding="utf-8") as f:
    saved = [json.loads(line) for line in f]

for record in saved:
    meta = record["metadata"]
    print(f"{meta['source']:<34} {meta['section']:<18} {len(record['text'].splitlines()):>3} lines")

# Employee IDs look like TN-AMD-10001. There must be NONE.
all_text = " ".join(record["text"] for record in saved)
print("Employee IDs found:", len(re.findall(r"TN-[A-Z]{3}-\d{5}", all_text)))
```

You should see:

```
Salary_Structure.xlsx              Assumptions         17 lines
Salary_Structure.xlsx              Grades               9 lines
Salary_Structure.xlsx              PT Slabs             9 lines
Salary_Structure.xlsx              Tax Slabs            7 lines
Holiday_and_Overtime_Policy.xlsx   Holiday Calendar    31 lines
Holiday_and_Overtime_Policy.xlsx   Optional Holidays   16 lines
Holiday_and_Overtime_Policy.xlsx   Holiday Summary      2 lines
Holiday_and_Overtime_Policy.xlsx   OT Rules            10 lines
Employee IDs found: 0
```

**`Employee IDs found` must be `0`.** If not, a personal-data sheet got in. Check `RULE_SHEETS`.

---

## 7. The complete cells, together

The same code as section 5, without the test prints. Copy this if you want one cell.

```python
import json
from datetime import datetime
from pathlib import Path

import openpyxl

DATA_FOLDER = Path("../../TechNova_Employee_Chatbot_Dataset/TechNova_Employee_Chatbot_Dataset")
OUTPUT_FILE = Path("output") / "excel_sheets.jsonl"

# ONLY these sheets are read. Every other sheet is skipped (personal data).
RULE_SHEETS = {
    "Salary_Structure.xlsx": ["Assumptions", "Grades", "PT_Slabs", "Tax_Slabs"],
    "Holiday_and_Overtime_Policy.xlsx": ["Holiday_Calendar", "Optional_Holidays", "Holiday_Summary", "OT_Rules"],
}


# One cell -> readable text (dates, %, numbers)
def cell_to_text(cell):
    value = cell.value
    if isinstance(value, datetime):
        return f"{value.day} {value:%B %Y}"
    if isinstance(value, float):
        if "%" in cell.number_format:
            return f"{value * 100:g}%"
        return f"{value:g}" if abs(value) < 1000 else f"{value:.0f}"
    return str(value).strip()


# One sheet -> one line per row: "Column: value; Column: value"
def sheet_to_lines(sheet):
    rows = list(sheet.iter_rows())
    columns = [cell.value for cell in rows[0]]
    lines = []
    for row in rows[1:]:
        parts = [f"{name}: {cell_to_text(cell)}"
                 for name, cell in zip(columns, row) if name and cell.value is not None]
        if parts:
            lines.append("; ".join(parts))
    return lines


# One Excel file -> one record per allowed sheet
def read_excel(path):
    workbook = openpyxl.load_workbook(path, data_only=True)
    records = []
    for sheet_name in RULE_SHEETS.get(path.name, []):
        records.append({
            "text": "\n".join(sheet_to_lines(workbook[sheet_name])),
            "metadata": {
                "source": path.name,
                "category": path.parent.name[2:].replace("_", " "),
                "section": sheet_name.replace("_", " "),
                "sheet": sheet_name,
            },
        })
    return records


# Run and save
all_records = []
for path in sorted(DATA_FOLDER.rglob("*.xlsx")):
    all_records.extend(read_excel(path))

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for record in all_records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Total sheets saved:", len(all_records))       # 8
```

---

## 8. Connecting it to Step 2 (chunking)

Step 2 turns these 8 sheets into chunks of at most 80 words. That code is in the Step 2 v3 guide, Step 2.4:
[`Step_2_Chunking/CHUNKING_V3_GUIDE.md`](../Step_2_Chunking/CHUNKING_V3_GUIDE.md)

It reads `../Step_1/output/excel_sheets.jsonl` and gives **32 Excel chunks**.

```
Step 1 (this guide)            Step 2 (chunking v3 guide)     Step 3/4 (v3 guide Step 2)
excel_sheets.jsonl  ───────→   32 chunks in chunks_v3  ───→   technova_v3 database
(8 sheets)
```

---

## 9. Checklist

- [ ] `openpyxl` installed
- [ ] 3 Excel files found
- [ ] 8 sheets read, all others skipped
- [ ] Dates look like `1 January 2025`, percentages like `50%`
- [ ] `output/excel_sheets.jsonl` has 8 records
- [ ] **`Employee IDs found: 0`**

---

## 10. What this simple version does NOT handle yet

| # | Problem | Example | For now |
|---|---|---|---|
| 1 | **Two tables in one sheet** | `Full_and_Final_Settlement.xlsx` / `Assumptions` | Skipped. Could be split by the empty row between them. |
| 2 | **Merged cells** | A title spread over 3 columns | Our rule sheets have none. |
| 3 | **Header not in row 1** | A sheet with a title row above the columns | Our rule sheets all start with the header. Check new sheets. |
| 4 | **New sheets** | HR adds `Shift_Allowance` | Skipped until you add it to `RULE_SHEETS`. This is on purpose. |
| 5 | **Old vs new rules** | `OT_Rules` has a 2025 column and a 2026 column | Fine: both are in the same line, and each is labelled. |

---

## 11. Next step

Go to the Step 2 v3 guide: [`Step_2_Chunking/CHUNKING_V3_GUIDE.md`](../Step_2_Chunking/CHUNKING_V3_GUIDE.md) (smaller chunks, clean-up, and these Excel sheets).

---

## Quick glossary

| Word | Meaning |
|---|---|
| **Workbook** | One Excel file. |
| **Sheet** | One tab inside the workbook. Our unit of one record. |
| **openpyxl** | The Python library that reads `.xlsx` files. |
| **`data_only=True`** | Read the result of formulas, not the formulas. |
| **`number_format`** | How Excel *shows* a number (for example as `%`). The stored value can be `0.5`. |
| **Allow list** | A list of what is allowed. Everything else is blocked. Safer than a list of what to block. |
| **Personal data** | Information about one person: name, salary, exits. Never put it in a chatbot that everyone can use. |
| **Self-describing line** | A row written as `Column: value; Column: value`, so it makes sense alone. |
