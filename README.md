# Tata-Play-Subscriber-Retention-Support-Copilot-Capstone-Project
my project  Capstone 

part A explanation  
first :created generate_data.py,mocl_llm.py in different files to get all data of csv files ,sub=2415,rechaages=13655, tickets=150 
step 2 we get the folders od plans.csv,subscribes.csv, recharges.csv ....
step3: installed python 3.12.7,numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, sentence-transformers 6.3.0, joblib 1.6.0.
step 4 :subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")
plans = pd.read_csv("data/raw/plans.csv") to remove the duplicate rows to clean and matches with the masai data given exact number partA step2,3(104 missing ages,116bmissing payment_mode),(auto renew no 1355,yes 1045)
step5 : created gitignore --wrote .venu\scripts\activate and to freeze requirements.txt
next sql lite installed and created file sql/queries.sql and used pandas to clean the data.
after succesful code we can see the data with names created subscribers.to_csv("data/clean/subscribers.csv",) recharges.to_csv("data/clean/recharges.csv",) plans.to_csv("data/clean/plans.csv",) data/rataplay.db 

part _b explanation 
step 1: using past clean dateused to generated class balance and compute recharges to find succ and fail recharges 
step 2 : joined the submerged fail_counts,succ_counts ,recency subscribers.
atep 3: spliting characteral and numerical columns to x and churned to y 
step 4: first split to 20% for testing and remaining to train and validation mentioned in part B :2b
as max_depth increases to 1-10 ,training accuracy climbs steadliy(0.815-0.957) because the tree individal training subscribers (while validation F1 =depth 5-7 (0.545)and droprs(0.44)at depth 10 -widening gap)
step 5:column transformer ,pipeline to compaire 3 task (RF,logistic regression, decision tree) and mentioned data in masai step 2,3,4 with fixed values (logistic-regression pipeline over C ∈ 0.01, 0.1, 1, 10, 100)(andom-forest pipeline (random_state=42) over n_estimators ∈ {50, 100, 150}, max_depth ∈ {3, 4, 5, 6, 8} and max_features ∈ {3, 4, 5})
LR=(c=10 is slightly more consistent across folds (cv=0.507-0.045)) RF=((cv=0.484-0.065)because a linear model has lower variance on 1440rows through random foresr)
step 6: alert threshold by cost, then evaluate once on the test set to predict the cost by policy (no action. offer everybody)-the cost of a threshold is 1,200 × (missed churners) + 300 × (needless offers).
we selected Turned random forest (t=0.30) because on the test set it achieves recall 0.718 (well above the 0.55 requirement) and F1 0.609 (above 0.50) at a total cost of INR 54,600—saving INR 69,000 (56%) compared to doing nothing (INR 123,600) and beating Logistic Regression's cost (INR 57,300)
step 7: feature imporatance of best estimator (top5, with lamba ) and save in  pipeline with joblib.dump to outputs/churn_model.joblib, reload it with joblib.load. 
support_calls_90d (RF importance =0.28, LR coef 1.07): More support calls strongly increase churn probability.
tenure_months (RF importance =0.09, LR coef =.51): Longer-tenured subscribers are significantly less likely to churn.
recency_days / n_failed_6m (RF importance =0.08, LR coef =0.31): Longer gaps since the last recharge and repeated failed payments increase churn risk.

part _c  explanation :
step 1 : (Why K=8 has lower inertia than K=2, because K=2 has the best silhouette) More clusters (K=8) place centroids closer to every subscriber, which always lowers total squared distance (inertia drops from 3,728.2 to 1,191.4), 
whereas K=2 splits the data into two broad, well-separated groups (silhouette = 0.420). Neither metric alone picks K because inertia keeps dropping all the way to K=N (over-fragmenting segments),
while K=2 is too coarse for marketing—so we choose K=4 where the elbow bends and four distinct, actionable customer segments emerge.
step 2 :(Segment Business Names & Recommended Actions):as results ,
Premium (~486 subscribers, high monthly recharge ~INR 942, lowest churn ~11%): VIP loyalty perks, priority support, and zero unnecessary discounting.
At-Risk (~784 subscribers, short tenure ~8.5 months, highest churn ~38%): Immediate proactive retention outreach, flexible plan downgrade options, and service health checks.
Loyal Core (~543 subscribers, long tenure, steady viewing & low churn): Annual lock-in rewards and targeted HD/sports add-on upsells.
Casual Low-Spend (~587 subscribers, lower viewing hours & lower monthly spend): Low-cost weekend/sports sachet packs to boost engagement without heavy discount spend.

Part _d explanation
step 1: Write llm_client.py with a function call_llm(messages, temperature=0.0, max_tokens=300) that: builds the Authorization: Bearer … and Content-Type headers; builds the payload (model "openai/gpt-4o-mini", messages, temperature, max_tokens)
