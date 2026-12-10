# Sample run report

Model: deepseek-v4.1-flash
Retriever: mock (4 fake ads)

| Question | Status | Sources | Input tokens | Output tokens | Seconds | Citations |
|---|---|---|---|---|---|---|
| python backend developer | success | mock_001 | 447 | 259 | 2.0 | OK |
| Which job needs PyTorch? | success | mock_002 | 402 | 101 | 2.1 | OK |
| Is there a remote machine learning job? | success | mock_002 | 502 | 105 | 1.3 | OK |
| speech recognition engineer degree requirement | success | mock_003 | 448 | 121 | 1.2 | OK |
| data analyst SQL skills | success | mock_004 | 392 | 126 | 1.7 | OK |
| part time data analyst | success | mock_004 | 392 | 159 | 1.4 | OK |
| What is the salary of the Python backend developer? | insufficient_info | - | 504 | 57 | 0.9 | - |
| chef cooking pizza | insufficient_info | - | 0 | 0 | 0.0 | - |

Total tokens: 3087 input, 928 output
Approx. cost of this run: 0.0010 usd

## Answers

### python backend developer

The ad for Python Backend Developer at Example Tech is located in Tehran and requires FastAPI, PostgreSQL and Docker experience, with a minimum of 2 years, onsite in Tehran [mock_001].

### Which job needs PyTorch?

The Machine Learning Engineer role at Data Co needs PyTorch to build NLP models [mock_002].

### Is there a remote machine learning job?

Yes. The ad for Machine Learning Engineer at Data Co is listed as Remote and says it is fully remote [mock_002].

### speech recognition engineer degree requirement

The Speech AI Engineer ad at Voice Lab says a Master degree is preferred [mock_003].

### data analyst SQL skills

The Data Analyst ad at Retail Group asks for SQL and Power BI skills to build dashboards; it also mentions part-time is possible and one year of experience [mock_004].

### part time data analyst

Yes, the Data Analyst role at Retail Group in Mashhad notes that part time is possible [mock_004].

### What is the salary of the Python backend developer?

The ads do not contain any salary information for the Python Backend Developer position at Example Tech [mock_001]. Salary details are missing.

### chef cooking pizza

اطلاعات کافی در آگهی‌های موجود پیدا نشد.
