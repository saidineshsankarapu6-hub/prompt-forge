"""
Seed banks for synthetic dataset generation.

Breadth matters more than volume here: the model only generalises to unseen
topics if training covers many domains and many ways of phrasing a request,
including the lazy, misspelled, three-word phrasing real users actually type.
"""

# ----------------------------------------------------------------------
# Topics by domain
# ----------------------------------------------------------------------

DOMAINS = {
    "tech": [
        "machine learning", "neural networks", "transformers in deep learning",
        "large language models", "computer vision", "reinforcement learning",
        "cloud computing", "kubernetes", "docker containers", "microservices",
        "rest apis", "graphql", "databases", "sql indexing", "nosql databases",
        "redis caching", "message queues", "system design", "load balancing",
        "distributed systems", "blockchain", "smart contracts", "cybersecurity",
        "penetration testing", "encryption", "zero trust architecture",
        "devops", "ci cd pipelines", "infrastructure as code", "terraform",
        "linux administration", "networking fundamentals", "dns", "http protocol",
        "quantum computing", "edge computing", "internet of things",
        "data engineering", "data pipelines", "apache spark", "web scraping",
        "operating systems", "compilers", "git version control",
    ],
    "programming": [
        "python", "javascript", "typescript", "react", "vue", "angular",
        "node js", "django", "flask", "fastapi", "rust", "go", "java",
        "spring boot", "c programming", "swift", "kotlin", "php", "laravel",
        "ruby on rails", "next js", "tailwind css", "css grid", "html forms",
        "async programming", "object oriented programming", "functional programming",
        "design patterns", "unit testing", "test driven development",
        "code refactoring", "memory leaks", "multithreading", "regular expressions",
        "api authentication", "jwt tokens", "websockets", "state management",
        "mobile app development", "flutter", "react native", "game development",
        "unity engine", "shell scripting", "automation scripts",
    ],
    "business": [
        "starting a business", "writing a business plan", "dropshipping",
        "ecommerce store", "saas business", "subscription pricing",
        "product market fit", "customer acquisition", "growth marketing",
        "content marketing", "seo", "email marketing", "social media marketing",
        "paid advertising", "google ads", "facebook ads", "influencer marketing",
        "brand building", "market research", "competitor analysis",
        "sales funnels", "cold outreach", "b2b sales", "pricing strategy",
        "unit economics", "cash flow management", "bookkeeping",
        "raising venture capital", "pitch decks", "angel investors",
        "bootstrapping a startup", "freelancing", "consulting business",
        "franchise business", "supply chain management", "inventory management",
        "customer retention", "churn reduction", "affiliate marketing",
        "print on demand", "small business taxes", "business registration",
    ],
    "science": [
        "climate change", "renewable energy", "solar panels", "nuclear fusion",
        "genetics", "crispr gene editing", "evolution", "human immune system",
        "vaccines", "antibiotics", "the human brain", "neuroscience",
        "photosynthesis", "plate tectonics", "black holes", "dark matter",
        "the big bang", "relativity", "quantum mechanics", "thermodynamics",
        "electromagnetism", "organic chemistry", "the periodic table",
        "ocean currents", "biodiversity loss", "microplastics", "space travel",
        "mars colonisation", "satellites", "artificial photosynthesis",
        "stem cells", "protein folding", "epidemiology", "nanotechnology",
    ],
    "finance": [
        "personal budgeting", "emergency funds", "index fund investing",
        "stock market basics", "compound interest", "retirement planning",
        "mutual funds", "exchange traded funds", "bonds", "real estate investing",
        "rental property", "home loans", "credit scores", "debt repayment",
        "cryptocurrency", "bitcoin", "portfolio diversification", "risk management",
        "inflation", "interest rates", "recession", "tax saving",
        "insurance planning", "financial independence", "side income",
        "freelance finances", "gold investment", "sip investing",
    ],
    "career": [
        "resume writing", "cover letters", "linkedin profile", "job interviews",
        "technical interviews", "behavioural interviews", "salary negotiation",
        "career change", "switching to tech", "getting a first job",
        "internships", "building a portfolio", "personal branding",
        "networking professionally", "remote work", "freelance career",
        "getting promoted", "performance reviews", "managing a team",
        "leadership skills", "public speaking", "workplace communication",
        "imposter syndrome", "burnout recovery", "work life balance",
        "upskilling", "certifications worth getting", "quitting a job",
    ],
    "creative": [
        "writing a novel", "short stories", "poetry", "screenwriting",
        "blog writing", "copywriting", "storytelling", "worldbuilding",
        "character development", "editing your own writing", "newsletters",
        "youtube scripts", "podcasting", "photography", "video editing",
        "graphic design", "logo design", "ui design", "colour theory",
        "typography", "music production", "songwriting", "digital art",
        "animation", "3d modelling", "creative block",
    ],
    "health": [
        "strength training", "running technique", "marathon training",
        "weight loss", "muscle gain", "nutrition basics", "protein intake",
        "intermittent fasting", "meal prep", "sleep quality", "insomnia",
        "stress management", "meditation", "anxiety management", "mental health",
        "posture correction", "back pain", "yoga", "flexibility training",
        "home workouts", "recovery and rest days", "hydration", "gut health",
        "vitamins and supplements", "quitting smoking", "screen time",
    ],
    "education": [
        "study techniques", "spaced repetition", "active recall", "note taking",
        "speed reading", "memory techniques", "exam preparation", "time management",
        "learning a language", "spanish", "japanese", "public school curriculum",
        "online courses", "self teaching", "critical thinking", "logic and reasoning",
        "research methods", "academic writing", "citations and referencing",
        "teaching children", "homeschooling", "learning maths", "calculus",
        "linear algebra", "statistics", "probability",
    ],
    "lifestyle": [
        "travel planning", "budget travel", "solo travel", "visa applications",
        "moving to a new country", "learning to cook", "meal planning",
        "home organisation", "minimalism", "gardening", "indoor plants",
        "home renovation", "interior design", "buying a car", "car maintenance",
        "pet care", "dog training", "parenting", "relationships",
        "productivity systems", "habit building", "journaling", "sustainable living",
        "reducing waste", "photography as a hobby", "chess", "board games",
    ],
    "humanities": [
        "world war two", "the cold war", "ancient rome", "the renaissance",
        "the industrial revolution", "colonialism", "the french revolution",
        "indian independence", "civil rights movement", "philosophy",
        "stoicism", "existentialism", "ethics", "political systems",
        "democracy", "capitalism", "socialism", "economics basics",
        "geopolitics", "international relations", "sociology", "psychology",
        "cognitive biases", "behavioural economics", "anthropology",
        "art history", "classical music", "mythology", "linguistics",
    ],
}

ALL_TOPICS = [t for topics in DOMAINS.values() for t in topics]

# Topics that plausibly pair with each intent. Using the full bank for every
# intent would teach nonsense pairings ("compare photosynthesis vs ...").
INTENT_DOMAINS = {
    "learn":    ["tech", "science", "programming", "humanities", "education", "finance"],
    "howto":    ["programming", "business", "lifestyle", "health", "creative", "tech", "career"],
    "compare":  ["programming", "tech", "finance", "business", "lifestyle"],
    "research": ["science", "business", "humanities", "tech", "finance"],
    "code":     ["programming", "tech"],
    "decide":   ["career", "finance", "programming", "business", "lifestyle"],
    "business": ["business", "finance"],
    "creative": ["creative"],
    "career":   ["career"],
    "analyze":  ["business", "finance", "science", "humanities", "tech"],
    "general":  list(DOMAINS.keys()),
}

# ----------------------------------------------------------------------
# Request phrasings
# ----------------------------------------------------------------------
# Mixed register on purpose: polished sentences, lazy fragments, and bare
# keywords, because that spread is what the deployed model receives.

REQUEST_TEMPLATES = {
    "learn": [
        "explain {t}", "explain {t} to me", "what is {t}", "what are {t}",
        "how does {t} work", "teach me {t}", "i want to understand {t}",
        "{t} explained", "give me an overview of {t}", "basics of {t}",
        "introduction to {t}", "help me understand {t}", "{t} fundamentals",
        "can you explain how {t} works", "i need to learn {t}",
        "why is {t} important", "{t}", "everything about {t}",
    ],
    "howto": [
        "how to {t}", "how do i {t}", "how can i {t}", "steps to {t}",
        "guide to {t}", "walk me through {t}", "i want to {t}",
        "show me how to {t}", "{t} tutorial", "help me {t}",
        "whats the process for {t}", "best way to {t}", "{t} step by step",
        "i need to {t} but dont know where to start",
    ],
    "compare": [
        "{a} vs {b}", "{a} or {b}", "compare {a} and {b}",
        "difference between {a} and {b}", "which is better {a} or {b}",
        "{a} vs {b} which should i use", "pros and cons of {a} vs {b}",
        "help me compare {a} and {b}", "{a} versus {b} for my project",
    ],
    "research": [
        "research {t}", "market analysis of {t}", "current state of {t}",
        "trends in {t}", "report on {t}", "whats happening with {t}",
        "give me a deep analysis of {t}", "market size of {t}",
        "latest developments in {t}", "future of {t}", "study on {t}",
    ],
    "code": [
        "write code for {t}", "help me with {t} code", "debug my {t} code",
        "how do i implement {t}", "{t} code example", "build {t}",
        "my {t} isnt working", "fix my {t}", "optimize my {t}",
        "write a function for {t}", "best practices for {t}",
        "im getting an error in {t}",
    ],
    "decide": [
        "should i learn {t}", "is {t} worth it", "should i invest in {t}",
        "help me decide about {t}", "is {t} right for me",
        "should i switch to {t}", "worth learning {t} in 2026",
        "do i need {t}", "help me choose between options for {t}",
    ],
    "business": [
        "business plan for {t}", "how to make money from {t}",
        "how to start {t}", "grow my {t} business", "marketing plan for {t}",
        "monetize {t}", "scale my {t}", "is {t} a good business",
        "strategy for {t}", "i want to start a business in {t}",
    ],
    "creative": [
        "write a blog post about {t}", "write an article on {t}",
        "help me write about {t}", "give me ideas for {t}",
        "write a story about {t}", "create content about {t}",
        "i need copy for {t}", "script about {t}", "brainstorm {t}",
    ],
    "career": [
        "{t} advice", "how to get better at {t}", "tips for {t}",
        "help me with {t}", "i struggle with {t}", "improve my {t}",
        "what do i need for {t}", "how important is {t} for my career",
        "getting started with {t}",
    ],
    "analyze": [
        "analyze {t}", "evaluate {t}", "critique {t}", "review {t}",
        "whats wrong with {t}", "assess {t}", "break down {t}",
        "give me an analysis of {t}", "is {t} actually effective",
    ],
    "general": [
        "{t}", "tell me about {t}", "i need info on {t}",
        "everything i should know about {t}", "{t} details",
        "give me information about {t}", "need help with {t}",
    ],
}

# ----------------------------------------------------------------------
# Optional-field banks
# ----------------------------------------------------------------------

AUDIENCES = [
    "a complete beginner with no technical background",
    "a solo founder with a small budget and no team",
    "a college student with limited time",
    "a working professional switching careers",
    "a small team of three engineers",
    "someone in india working with rupees",
    "a non-technical manager who needs to make a decision",
    "a self-taught developer with two years of experience",
    "a parent with only an hour a day to spare",
    "a freelancer trying to raise their rates",
    "a final year student preparing for placements",
    "someone who has tried this before and failed",
    "a hobbyist doing this on weekends",
    "a startup preparing to raise a seed round",
    "a remote worker in a different timezone from the team",
    "an absolute beginner who gets overwhelmed easily",
]

INCLUDES = [
    "real pricing and current costs",
    "specific tool and product names",
    "recent data with dates",
    "examples relevant to the indian market",
    "free and low-cost options",
    "a realistic timeline",
    "common beginner mistakes",
    "copy-paste ready examples",
    "numbers and benchmarks",
    "a comparison table",
    "sources i can verify",
    "beginner-friendly explanations of any jargon",
    "at least three concrete alternatives",
    "what this actually costs per month",
]

AVOIDS = [
    "generic advice i could find anywhere",
    "fluff and filler",
    "recommending paid courses",
    "oversimplifying the hard parts",
    "hedging and vague language",
    "assuming i have a big budget",
    "marketing speak",
    "outdated information",
    "long introductions before the actual answer",
    "telling me to consult an expert without giving me the substance",
    "repeating my question back to me",
    "listing options without recommending one",
]
