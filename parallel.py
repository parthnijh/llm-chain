from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel
import os
from dotenv import load_dotenv
load_dotenv()
model1=ChatGoogleGenerativeAI(model="gemini-2.5-flash",api_key=os.getenv("GEMINI_API_KEY"))
model2=ChatGoogleGenerativeAI(model="gemini-2.5-flash",api_key=os.getenv("GEMINI_API_KEY"))
prompt1=PromptTemplate(template="Generate short and simple notes from the following text \n {text}",input_variables=["text"])
parser=StrOutputParser()

prompt2=PromptTemplate(template="generate 5 questions and answers from the following text \n {text} ",input_variables=["text"])
prompt3=PromptTemplate(template="merge the provided notes and quiz into a single document \n {notes} and {quiz} ",input_variables=["notes","quiz"])
parallel_chain=RunnableParallel({
    'notes':prompt1 | model1 | parser,
    "quiz":prompt2 | model2 | parser
})
merge_chain=prompt3 | model1 | parser
chain=parallel_chain | merge_chain
text="""
The Science of Rainbows 🌈

Rainbows are one of nature’s most beautiful optical phenomena. They occur when sunlight interacts with water droplets in the atmosphere. Here’s how it works:

Refraction – When sunlight enters a raindrop, it bends because light travels at different speeds in air and water. This bending separates the light into its different wavelengths (colors).

Reflection – Inside the droplet, the light reflects off the back surface of the water droplet.

Refraction again – As the light exits the droplet, it bends a second time, spreading the colors even more.

This process produces the familiar spectrum of colors: red, orange, yellow, green, blue, indigo, and violet (ROYGBIV). The colors are always in the same order because each wavelength of light bends by a slightly different amount.

🌍 Fun facts:

A rainbow is actually a full circle of light, but we usually only see an arc because the ground blocks the bottom half.

Sometimes, a faint “double rainbow” appears. The second one forms when light reflects twice inside the droplet, and its colors are reversed.

You can’t physically “touch” a rainbow — it’s an optical illusion created by your perspective.

Rainbows remind us that science and beauty often go hand in hand: physics explains them, but their sight still feels magical.
"""
result=chain.invoke({"text":text})
print(result)