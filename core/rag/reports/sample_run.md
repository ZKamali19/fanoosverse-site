# Sample run report

Model: deepseek-v4.1-flash
Retriever: mock (4 fake ads)

| Question | Status | Sources | Input tokens | Output tokens | Seconds | Citations |
|---|---|---|---|---|---|---|
| python backend developer | success | mock_001 | 447 | 98 | 1.5 | OK |
| Which job needs PyTorch? | success | mock_002 | 402 | 91 | 1.0 | OK |
| Is there a remote machine learning job? | success | mock_002 | 502 | 122 | 1.1 | OK |
| speech recognition engineer degree requirement | success | mock_003 | 448 | 133 | 2.1 | OK |
| data analyst SQL skills | success | mock_004 | 392 | 127 | 1.6 | OK |
| part time data analyst | success | mock_004 | 392 | 146 | 1.8 | OK |
| What is the salary of the Python backend developer? | insufficient_info | - | 504 | 61 | 1.2 | - |
| chef cooking pizza | insufficient_info | - | 0 | 0 | 0.0 | - |

Total tokens: 3087 input, 778 output
Approx. cost of this run: 0.0009 usd

## Answers

### python backend developer

Example Tech is hiring a Python Backend Developer in Tehran. The role requires FastAPI, PostgreSQL and Docker experience, with a minimum of 2 years of experience, and it is onsite in Tehran [mock_001].

### Which job needs PyTorch?

The Machine Learning Engineer role at Data Co needs PyTorch [mock_002].

### Is there a remote machine learning job?

Yes. The ad for Machine Learning Engineer at Data Co is listed as Remote and says it is fully remote [mock_002].

### speech recognition engineer degree requirement

For the Speech AI Engineer role at Voice Lab, a Master degree is preferred [mock_003].

### data analyst SQL skills

The Data Analyst ad at Retail Group in Mashhad asks for SQL and Power BI skills to build dashboards; part time is possible and one year experience is required [mock_004].

### part time data analyst

Yes — the Data Analyst role at Retail Group in Mashhad says part time is possible. It requires SQL and Power BI skills to build dashboards, with one year experience [mock_004].

### What is the salary of the Python backend developer?

The ads do not contain any salary information for the Python Backend Developer position at Example Tech [mock_001]. Salary details are missing from the provided ads.

### chef cooking pizza

اطلاعات کافی در آگهی‌های موجود پیدا نشد.
