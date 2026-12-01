# AI-Use Log

**Name:** Bohdana Prysiazhniuk  
**Assignment:** Religion in Europe, 2036 (individual homework): believing, belonging and practising, one European country, EVS/WVS joint file

Date: 2026-11-29 – 2026-12-01

## 1. Tool / tier / date

ChatGPT (OpenAI) Plan: Free. 2026-11-29

<https://chatgpt.com/share/6b0c5bd9-af44-83eb-ad6c-fe4182d95383>

Claude (claude.ai, web chat interface), model Claude Sonnet 5.5. Plan: Free. 2026-11-29 – 2026-12-01.

<https://claude.ai/share/20dcc661-d7c7-41d4-b102-95991991d539>

## 2. Exact prompts used (verbatim, in order)

The following prompts were submitted to **ChatGPT**:

1.  *"напиши команду R - створи новий датасет з існуючого з умовою, що стовбець 1 = FR"*

2.  *"існуюючий - EVS_WVS_Joint_R_v5_0 новий - France стовбець - cntry_AN значення - FR"*

3.  *"напиши з самого початку цей код (що потрібно підключити)"*

4.  *"команда - зберегти як таблицю датасет France"*

The following prompts were submitted to **Claude**:

**1.** *\[uploaded BG_EVS.csv, BG_EVS_after.csv\] “HOMEWORK: "Religion in Europe, 2036" (individual)*  
  
*Question: what will religion in Europe look like in 2036 — who will believe, who will belong, and who will practise?*  
  
*Data: the joint EVS/WVS file (free after registering with GESIS or WVSA). Choose one European country other than Poland with at least three survey waves.*  
  
*What you build:*  
*1. A small system (code or notebook) that calculates believing, belonging and practice by birth cohort and by wave.*  
*2. A forecast of each of the three dimensions to 2036, with a range (not a single number).*  
*3. A self-test: use your system to "predict" a past wave you already have (a back-cast) and show how close it gets.*  
*4. A one-page scenario for a general reader: what religion in your country will look like in 2036, and why.”*

**2.** *“where can i run a code”*

**3.** *“do I need to upload BG_EVS_after?”*

**4.** *\[screenshot of my Google Colab notebook showing the error NameError: name 'Path' is not defined; no text\]*

**5.** *\[attached excerpt_from_previous_claude_message.txt, the line “Download the output folder when it finishes.”\] “how to do it”*

**6.** *“AI-use log (required), with four elements: tool, tier and date; your exact prompts, verbatim; what you did with the AI's output, and why; at least one claim checked against a named source.”*

**7.** *\[uploaded Prysiazhniuk_AI_Use_Log.pdf, my earlier log as the reference example\] “create a document with same format as this one”*

**8.** *“Check the claim: unweighted 2017 age structure (S017 distorts age), Gompertz mortality calibrated  
so 66% of 2017 adults are alive in 2036, 5.9M adults in 2017, births 2000-2018 about 1.33M. Source 1 (<https://www.nsi.bg/en/press-release/population-and-demographic-processes-in-2017-5674>): As of 31 December 2017 the population of Bulgaria is 7 050 034 persons, representing 1.4% of the EU population. Compared to 2016, the population decreases by 51 825 persons.  
There are 63 955 live born children in 2017. The number of live births decreases by 1 029 compared to the previous year.  
The number of deaths in 2017 is 109 791 and the crude mortality rate - 15.5‰. Compared to the previous year the number of deaths increases by 2 211. Source 2 (<https://www.nsi.bg/en/press-release/population-and-demographic-processes-9002>)”*

**9.** *“write a short version for 2025 as "As of 31 December 2017 the population of Bulgaria is 7 050 034 persons, representing 1.4% of the EU population. Compared to 2016, the population decreases by 51 825 persons. There are 63 955 live born children in 2017. The number of live births decreases by 1 029 compared to the previous year. The number of deaths in 2017 is 109 791 and the crude mortality rate - 15.5‰. Compared to the previous year the number of deaths increases by 2 211". Write a paragraph: do birth and death figures match the one in the code and claim?”*

## 3. What I did with the output

### ChatGPT

I later changed the country I was examined to BG – Bulgaria (for some time thought it was Belgium but then checked it with open sources), so Chat helps me to understand the core of the code. It did not write a code solely by itself.

### Claude

Mostly I used the AI as a builder and then checked, ran and questioned what it produced, rather than taking it as final:

- Ran the code myself. Instead of only reading the AI's reported results, I asked where to run it (prompt 2), set it up in Google Colab and ran both scripts on the data file (prompt 4 screenshot), so the tables and figures come from my own run.
- Asked before assuming about the second data file. I asked whether BG_EVS_after.csv was needed (prompt 3). The AI explained that it holds only the 2017 wave in a newer layout, so using both files would count 2017 twice, so I used only BG_EVS.csv.
- Debugged a failure instead of ignoring it. My first attempt failed because I typed the data-path line into a notebook cell instead of the script. I sent the screenshot (prompt 4) and changed the path inside religion2036.py as advised – this attempt was successful.
- Got the results out of the notebook. I asked how to download the output folder (prompt 5).
- Kept the limits the AI reported. The AI reported that its self-test works well with three training waves (errors under 3 percentage points) but fails with two (overshoot of 5–21 points), that its wide stress range covers the truth only because it is so wide, and that several demographic inputs were its own assumptions. I kept these caveats in my write-up rather than presenting the forecast as certain.
- I checked the claim about birth and death figures in 2017 against official sources (NSI “Population and Demographic Processes in 2017”) Also I checked the assumption of adult mortality rate in 2036 against newer data of NSI “Population and Demographic processes - 2025 - final data”.

## 4. Claims I checked

Claim: unweighted 2017 age structure (S017 distorts age), Gompertz mortality calibrated so 66% of 2017 adults are alive in 2036, 5.9M adults in 2017, births 2000-2018 about 1.33M.

Sources checked against: National Statistical Institute of Bulgaria, press release “Population and Demographic Processes in 2017” (<https://www.nsi.bg/en/press-release/population-and-demographic-processes-in-2017-5674>) and “Population and Demographic processes - 2025 - final data” (<https://www.nsi.bg/en/press-release/population-and-demographic-processes-9002>).

Result:

As of 31 December 2017, the population of Bulgaria is 7 050 034 persons, representing 1.4% of the EU population. Compared to 2016, the population decreases by 51 825 persons. There are 63 955 live born children in 2017. The number of live births decreases by 1 029 compared to the previous year. The number of deaths in 2017 is 109 791 and the crude mortality rate - 15.5‰. Compared to the previous year the number of deaths increases by 2 211.

As of 31 December 2025, the population of Bulgaria is 6 423 207 persons. Compared to 2024, the population decreases by 14 153 persons (0.22%). There are 50 241 live born children in 2025. The number of deaths in 2025 is 99 479.

The 2017 figures match. The code uses 63,955 live births for 2017, and NSI reports exactly that. The 2025 figures don't test the code, because its births list stops at 2018. Those births (people aged 18 by 2036) are all the forecast needs, and the 50,241 births in 2025 belong to children who will not be adults in 2036. They do show how far the numbers have fallen, about 21% below 2017. The deaths also fit the claim. The code assumes that 66% of 2017 adults are alive in 2036, which implies about 2.0 million deaths over 19 years, or roughly 105,000 a year. NSI's 99,479 deaths in 2025 (9% below 2017's 109,791) sit slightly under that. At that pace about 68% would survive, so the 66% is a little pessimistic. The effect on the results is small (mortality ±20% moved them by 0.5 pp or less). One caveat is that the 2025 deaths come from a smaller population, so the comparison is only approximate.
