from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
load_dotenv()
model=ChatGoogleGenerativeAI(model="gemini-2.5-flash",api_key=os.getenv("GEMINI_API_KEY"))

prompt=PromptTemplate(template="write a report about {topic}",input_variables=["topic"])
parser=StrOutputParser()

prompt1=PromptTemplate(template="summarise {topic} ",input_variables=["topic"])
chain=prompt | model | parser  | prompt1 | model | parser 
result=chain.invoke({"topic":"shaheed sukhdev college of business studies"})
print(result)
chain.get_graph().print_ascii()