from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser,PydanticOutputParser
from langchain.schema.runnable import RunnableParallel,RunnableBranch,RunnableLambda
from pydantic import BaseModel,Field
from typing import Literal
import os
from dotenv import load_dotenv
load_dotenv()
class Feedback(BaseModel):
    sentiment:Literal["positive","negative"]=Field(description="classify the sentiment of the feedback"),
    feedback:str

parser=PydanticOutputParser(pydantic_object=Feedback)
parser2=StrOutputParser()
prompt=PromptTemplate(template="classify the sentiment of the following feedback \n {feedback} {format_instructions}",
                      input_variables=["feedback"],
                      partial_variables={"format_instructions":parser.get_format_instructions()})
model1=ChatGoogleGenerativeAI(model="gemini-2.5-flash",api_key=os.getenv("GEMINI_API_KEY"))
classifierchain = prompt | model1 | parser | RunnableLambda(
    lambda x: {"sentiment": x.sentiment, "feedback": x.feedback}
)


prompt2=PromptTemplate(template="write an appropriate response to this positive feedback,just one no options and stuff the most apt possible \n {feedback}",input_variables=["feedback"])
prompt3=PromptTemplate(template="write an appropriate response to this negative feedback,just one no options and stuff the most apt possible\n {feedback}",input_variables=["feedback"])
branch_chain = RunnableBranch(
    (lambda x: x["sentiment"] == "positive", prompt2 | model1 | parser2),
    (lambda x: x["sentiment"] == "negative", prompt3 | model1 | parser2),
    RunnableLambda(lambda x: "cant find sentiment")
)

merge_chain=classifierchain | branch_chain
result=merge_chain.invoke({"feedback":"this is such a worthless phone ,total waste of my money"})
print(result)
