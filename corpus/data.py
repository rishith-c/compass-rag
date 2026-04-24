"""COMPASS demo corpus — 15 original short passages.

Each document is (title, content, source). Content is 1-3 paragraphs of
original prose. No copyrighted text is included.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class Document:
    """An immutable corpus document."""

    title: str
    content: str
    source: str


_DOCS: Tuple[Document, ...] = (
    Document(
        title="The Water Cycle",
        content=(
            "The water cycle describes the continuous movement of water between the "
            "atmosphere, the land, and the oceans. Solar energy drives the cycle by "
            "evaporating water from surface reservoirs — primarily the ocean but also "
            "lakes, rivers, and moist soil — into vapor that rises through the lower "
            "atmosphere.\n\n"
            "As vapor cools at altitude it condenses onto tiny particles, forming "
            "clouds. When droplets grow large enough to overcome updrafts, they fall "
            "as precipitation: rain, snow, sleet, or hail. Some precipitation lands "
            "on vegetation and evaporates again; the rest runs off into streams or "
            "soaks into the ground.\n\n"
            "Groundwater moves slowly through aquifers and eventually rejoins rivers "
            "or the ocean, closing the loop. Humans alter the cycle through damming, "
            "irrigation, deforestation, and climate change, all of which shift where "
            "and when water becomes available."
        ),
        source="compass/earth-science/water-cycle",
    ),
    Document(
        title="The French Revolution: An Overview",
        content=(
            "The French Revolution began in 1789 with the collapse of royal finances "
            "and the calling of the Estates-General, an assembly that had not met "
            "for 175 years. Facing bread shortages and a rigid tax system that "
            "exempted nobles and clergy, the Third Estate declared itself a National "
            "Assembly and swore the Tennis Court Oath to write a constitution.\n\n"
            "The storming of the Bastille on July 14 turned discontent into open "
            "revolution. The Assembly abolished feudal privileges, passed the "
            "Declaration of the Rights of Man, and later executed Louis XVI. The "
            "Reign of Terror under the Jacobins used the guillotine against "
            "perceived enemies of the revolution, including many former revolutionaries.\n\n"
            "The revolution ended feudalism in France, spread ideas of popular "
            "sovereignty across Europe, and created legal and administrative "
            "structures — like the metric system and the Napoleonic Code — that "
            "long outlasted the revolution itself."
        ),
        source="compass/history/french-revolution",
    ),
    Document(
        title="How Vaccines Work",
        content=(
            "Vaccines train the immune system to recognize a specific pathogen "
            "without causing the disease. They contain an antigen — a weakened "
            "virus, an inactivated virus, a protein fragment, or a piece of genetic "
            "code that tells cells to produce a harmless fragment of the pathogen.\n\n"
            "When the immune system encounters the antigen, it generates "
            "antibodies and memory B cells. If the real pathogen later invades, "
            "those memory cells multiply quickly and neutralize it before it can "
            "establish an infection. This is why vaccinated individuals either do "
            "not get sick or experience milder illness.\n\n"
            "Widespread vaccination produces herd immunity: when enough of a "
            "population is immune, the pathogen cannot find susceptible hosts and "
            "transmission collapses. This protects people who cannot be vaccinated, "
            "such as newborns and the immunocompromised."
        ),
        source="compass/biology/vaccines",
    ),
    Document(
        title="Basic Principles of the Stock Market",
        content=(
            "A stock market is a venue where investors buy and sell ownership shares "
            "in publicly traded companies. Each share represents a fractional claim "
            "on the company's assets and earnings. Prices emerge from the continuous "
            "auction between buyers and sellers, reflecting their beliefs about "
            "future cash flows, risks, and alternatives.\n\n"
            "Companies issue shares through an initial public offering to raise "
            "capital. After listing, shares trade on secondary markets like "
            "exchanges. Indexes such as the S&P 500 aggregate many companies into a "
            "single number that tracks broad market performance.\n\n"
            "Prices can move for reasons unrelated to a specific company — interest "
            "rate changes, sentiment shifts, or macroeconomic news. Over the long "
            "run, diversified equity holdings have historically outpaced cash and "
            "bonds, but short-term volatility is significant and losses are possible."
        ),
        source="compass/finance/stock-market-basics",
    ),
    Document(
        title="What is Entropy?",
        content=(
            "Entropy is a measure of how many microscopic arrangements correspond "
            "to a given macroscopic state. A deck of cards in factory order has low "
            "entropy: one specific arrangement. A shuffled deck has high entropy: "
            "any of 52! arrangements would look 'shuffled' to us.\n\n"
            "The second law of thermodynamics states that the entropy of an isolated "
            "system tends to increase over time. Heat flows from hot to cold, ink "
            "disperses in water, and buildings decay — all because disordered "
            "macrostates have astronomically more microstates than ordered ones.\n\n"
            "In information theory, Shannon entropy measures the average "
            "unpredictability of a message. A fair coin has one bit of entropy per "
            "flip; a biased coin has less. The two meanings are deeply connected: "
            "both quantify how much we do not know about a system."
        ),
        source="compass/physics/entropy",
    ),
    Document(
        title="The Scientific Method",
        content=(
            "The scientific method is a disciplined approach to figuring out how "
            "the world works. It begins with observation: noticing a phenomenon that "
            "demands explanation. A researcher then proposes a hypothesis — a "
            "tentative, testable claim about the cause.\n\n"
            "The next step is experiment. A good experiment isolates the variable "
            "of interest while controlling confounds, producing data that can either "
            "support or falsify the hypothesis. Results are analyzed statistically "
            "to judge whether they exceed what chance alone would produce.\n\n"
            "Findings are shared through publication and peer review, then "
            "replicated by independent teams. A hypothesis that survives many "
            "attempts at falsification becomes a theory, which in turn remains "
            "provisional — open to revision if new evidence demands it."
        ),
        source="compass/philosophy/scientific-method",
    ),
    Document(
        title="Photosynthesis",
        content=(
            "Photosynthesis is the process by which plants, algae, and some "
            "bacteria convert sunlight into chemical energy. Chlorophyll in "
            "chloroplasts absorbs light, primarily red and blue wavelengths, and "
            "uses that energy to split water molecules into oxygen, protons, and "
            "electrons.\n\n"
            "In the light-dependent reactions, electrons flow through a chain of "
            "proteins to generate ATP and NADPH. In the light-independent Calvin "
            "cycle, these energy carriers power the fixation of carbon dioxide into "
            "glucose and other carbohydrates.\n\n"
            "Photosynthesis underpins nearly all life on Earth: it produces the "
            "oxygen we breathe and the organic molecules that feed the entire food "
            "chain. Ancient photosynthesizing microbes transformed the atmosphere "
            "billions of years ago, enabling the evolution of complex life."
        ),
        source="compass/biology/photosynthesis",
    ),
    Document(
        title="Supply and Demand",
        content=(
            "Supply and demand is the basic model for how prices form in a market "
            "economy. The demand curve shows how much of a good buyers want at each "
            "price; usually it slopes downward, because lower prices attract more "
            "buyers. The supply curve shows how much producers are willing to sell "
            "at each price; usually it slopes upward, because higher prices justify "
            "higher production costs.\n\n"
            "The two curves meet at the equilibrium price, where the quantity "
            "supplied equals the quantity demanded. If demand rises — perhaps "
            "because incomes grow — the demand curve shifts right and the new "
            "equilibrium has a higher price and higher quantity. If supply falls — "
            "perhaps because a key input becomes scarce — the supply curve shifts "
            "left and the new equilibrium has a higher price and lower quantity.\n\n"
            "Real markets include frictions the model abstracts away: taxes, "
            "information asymmetries, and market power. But the core intuition — "
            "that prices adjust until buyers and sellers agree — travels remarkably "
            "far."
        ),
        source="compass/economics/supply-demand",
    ),
    Document(
        title="Sleep and Memory",
        content=(
            "Sleep plays an active role in learning and memory. During slow-wave "
            "sleep, the brain replays patterns of neural activity that occurred "
            "during the day, strengthening connections between neurons that fired "
            "together. This process, called consolidation, converts fragile "
            "short-term memories into durable long-term ones.\n\n"
            "Rapid eye movement sleep, when vivid dreams occur, is associated with "
            "integrating new information with existing knowledge and with "
            "emotional processing. Selective REM deprivation impairs performance "
            "on tasks that require making novel connections or applying learned "
            "rules to new situations.\n\n"
            "Chronic sleep loss degrades attention, mood regulation, and immune "
            "function, and is linked with long-term risks including cardiovascular "
            "disease and dementia. Most healthy adults need seven to nine hours per "
            "night, though individual variation is real."
        ),
        source="compass/health/sleep-memory",
    ),
    Document(
        title="Plate Tectonics",
        content=(
            "Earth's rigid outer shell is broken into about a dozen large plates "
            "and many smaller ones. These plates ride on the hotter, partially "
            "molten asthenosphere below, driven by convection currents in the "
            "mantle. Plate motion is slow by human standards — a few centimeters "
            "per year — but over millions of years it reshapes continents.\n\n"
            "Where plates pull apart, new crust forms; mid-ocean ridges are "
            "classic examples. Where plates collide, mountain ranges rise, like "
            "the Himalayas from India colliding with Asia. Where one plate dives "
            "beneath another, deep ocean trenches form and volcanic arcs erupt.\n\n"
            "Most earthquakes concentrate along plate boundaries, where stress "
            "accumulates until a sudden slip releases the built-up energy. "
            "Understanding plate tectonics transformed geology in the 1960s, "
            "uniting previously disconnected observations into a single theory."
        ),
        source="compass/earth-science/plate-tectonics",
    ),
    Document(
        title="Black Holes",
        content=(
            "A black hole is a region of spacetime where gravity is so strong that "
            "nothing, not even light, can escape. The boundary is called the event "
            "horizon. Outside the horizon, a black hole behaves like an ordinary "
            "mass: planets and stars can orbit at a safe distance.\n\n"
            "Stellar-mass black holes form when massive stars exhaust their fuel "
            "and collapse. Supermassive black holes, millions to billions of times "
            "the sun's mass, sit at the centers of most galaxies, including our "
            "own Milky Way. How they grew so large remains an open question.\n\n"
            "Although black holes emit no light, astronomers detect them through "
            "the gravitational influence they exert on nearby matter and through "
            "the glow of accretion disks that spiral into them. In 2019 the Event "
            "Horizon Telescope published the first image of the silhouette of a "
            "black hole."
        ),
        source="compass/astronomy/black-holes",
    ),
    Document(
        title="The Printing Press",
        content=(
            "Johannes Gutenberg's movable-type printing press, developed in the "
            "mid-15th century, transformed the transmission of knowledge in Europe. "
            "Before the press, books were copied by hand: slow, expensive, and "
            "error-prone. A single scribe could produce perhaps one book per year.\n\n"
            "With movable type, a shop could produce hundreds of identical copies "
            "in the time it had previously taken to make one. Prices fell, literacy "
            "spread, and ideas circulated faster than at any previous point in "
            "history. The Protestant Reformation, the Scientific Revolution, and "
            "the Enlightenment all depended on cheap printed matter.\n\n"
            "The social consequences cut in many directions. Printing spread "
            "scientific breakthroughs but also pamphlets of propaganda; it expanded "
            "access to sacred texts but also amplified religious conflict. Every "
            "major communications technology since has echoed this dual nature."
        ),
        source="compass/history/printing-press",
    ),
    Document(
        title="Basic Principles of Cryptography",
        content=(
            "Cryptography transforms information so that only authorized parties "
            "can read it. Symmetric-key cryptography uses a single shared secret for "
            "both encryption and decryption; it is fast but requires secure key "
            "exchange. Public-key cryptography uses a pair of keys — one public, "
            "one private — that enable secure communication between parties who "
            "have never met.\n\n"
            "Modern systems combine both: a public-key handshake negotiates a "
            "fresh symmetric key, then bulk data flows through efficient symmetric "
            "ciphers. This pattern underlies TLS, the protocol that secures most "
            "of the web.\n\n"
            "Cryptographic strength rests on assumptions — typically that certain "
            "mathematical problems, like factoring large integers or computing "
            "discrete logarithms, are infeasible. Quantum computers, if large "
            "enough, would break several widely used systems, which is why "
            "post-quantum cryptography is an active research area."
        ),
        source="compass/computer-science/cryptography",
    ),
    Document(
        title="Cognitive Biases",
        content=(
            "Human reasoning systematically departs from textbook rationality in "
            "predictable ways. Psychologists call these departures cognitive biases. "
            "Anchoring: the first number we see disproportionately influences our "
            "estimates. Availability: we judge events more likely if examples come "
            "readily to mind.\n\n"
            "Confirmation bias leads us to seek evidence supporting our existing "
            "beliefs and to discount evidence against them. The sunk-cost fallacy "
            "convinces us to continue failing projects because we have already "
            "invested in them. Overconfidence makes our certainty outrun our "
            "accuracy.\n\n"
            "Awareness of these biases is a partial remedy. Checklists, "
            "pre-commitments, adversarial review, and quantitative evidence can "
            "counter our intuitions when stakes are high. But we do not outgrow "
            "our biases; at best we learn to design around them."
        ),
        source="compass/psychology/cognitive-biases",
    ),
    Document(
        title="Climate Change Basics",
        content=(
            "Earth's climate has always shifted, but the rapid warming observed "
            "since the industrial revolution is driven primarily by human activity. "
            "Burning fossil fuels releases carbon dioxide, which traps infrared "
            "radiation and raises the average temperature of the atmosphere and "
            "oceans.\n\n"
            "Consequences include melting glaciers and ice sheets, rising sea "
            "levels, more frequent heat waves, and shifts in precipitation patterns "
            "that stress agriculture and water supplies. Ocean acidification, "
            "caused by CO2 dissolving into seawater, harms coral reefs and "
            "shell-forming organisms.\n\n"
            "Mitigation focuses on reducing emissions — electrifying transportation, "
            "decarbonizing the power grid, improving energy efficiency — while "
            "adaptation addresses unavoidable impacts through flood defenses, "
            "drought-resistant crops, and resilient infrastructure. Both strategies "
            "are needed; neither alone is sufficient."
        ),
        source="compass/earth-science/climate-change",
    ),
)


def load_corpus() -> List[Document]:
    """Return the demo corpus as a list of Document objects."""
    return list(_DOCS)


def corpus_stats() -> dict:
    """Return simple statistics about the corpus."""
    docs = load_corpus()
    total_chars = sum(len(d.content) for d in docs)
    total_words = sum(len(d.content.split()) for d in docs)
    return {
        "num_docs": len(docs),
        "total_chars": total_chars,
        "total_words": total_words,
        "avg_chars_per_doc": total_chars // max(len(docs), 1),
        "avg_words_per_doc": total_words // max(len(docs), 1),
    }
