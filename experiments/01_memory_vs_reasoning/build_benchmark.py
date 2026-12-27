
"""Build a 96-item 4-choice benchmark (48 memory, 48 computation).
Answer letters are assigned deterministically so each track has exactly 12 A/B/C/D.

The evaluated set is the committed benchmark.json. This script writes
benchmark_rebuilt.json and leaves benchmark.json unchanged, because the
current item list differs from the committed file on 4 memory items.
"""
import json, random
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (question, correct, [3 distractors], category)
MEM = [
 ('In what year was the Treaty of Tordesillas signed?', '1494', ['1492', '1519', '1453'], 'wars_history'),
 ("The Thirty Years' War began in which year?", '1618', ['1648', '1600', '1630'], 'wars_history'),
 ("Which treaty ended the Thirty Years' War in 1648?", 'Peace of Westphalia', ['Peace of Augsburg', 'Treaty of Utrecht', 'Treaty of Paris'], 'wars_history'),
 ('The Peloponnesian War was fought between Athens and which other Greek city-state?', 'Sparta', ['Corinth', 'Thebes', 'Argos'], 'wars_history'),
 ('The Punic Wars were fought between Rome and which rival power?', 'Carthage', ['Greece', 'Persia', 'Egypt'], 'wars_history'),
 ('The Battle of Actium in 31 BC was a decisive victory for Octavian over which opponents?', 'Mark Antony and Cleopatra', ['Pompey and Crassus', 'Brutus and Cassius', 'Hannibal and Hasdrubal'], 'wars_history'),
 ('Which treaty ended the First Opium War between Britain and China in 1842?', 'Treaty of Nanking', ['Treaty of Tientsin', 'Treaty of Shimonoseki', 'Treaty of Peking'], 'wars_history'),
 ('In what year was the Battle of Midway fought?', '1942', ['1941', '1943', '1944'], 'wars_history'),
 ('The Battle of Agincourt in 1415 was fought during which war?', "The Hundred Years' War", ['The Wars of the Roses', "The Thirty Years' War", "The Seven Years' War"], 'wars_history'),
 ('The Congress of Vienna, which redrew Europe after the Napoleonic Wars, concluded in which year?', '1815', ['1812', '1821', '1805'], 'wars_history'),
 ('Which English king was defeated by William the Conqueror at the Battle of Hastings?', 'Harold II', ['Edward the Confessor', 'William II', 'Henry I'], 'wars_history'),
 ('The Battle of Tours in 732 was won by which Frankish leader?', 'Charles Martel', ['Charlemagne', 'Clovis I', 'Pepin the Short'], 'wars_history'),
 ('In what year did the Byzantine capital Constantinople fall to the Ottoman Empire?', '1453', ['1492', '1204', '1389'], 'geography'),
 ('What is the capital of Kazakhstan?', 'Astana', ['Almaty', 'Shymkent', 'Karaganda'], 'geography'),
 ('What is the capital of Tanzania?', 'Dodoma', ['Dar es Salaam', 'Arusha', 'Mwanza'], 'geography'),
 ('What is the capital of Myanmar?', 'Naypyidaw', ['Yangon', 'Mandalay', 'Bago'], 'geography'),
 ("What is the capital of Ivory Coast (Cote d'Ivoire)?", 'Yamoussoukro', ['Abidjan', 'Bouake', 'Daloa'], 'geography'),
 ('What is the capital of Bhutan?', 'Thimphu', ['Paro', 'Punakha', 'Phuntsholing'], 'geography'),
 ('What is the capital of Laos?', 'Vientiane', ['Luang Prabang', 'Pakse', 'Savannakhet'], 'geography'),
 ('What is the capital of Liechtenstein?', 'Vaduz', ['Schaan', 'Balzers', 'Triesen'], 'geography'),
 ('What is the capital of Mongolia?', 'Ulaanbaatar', ['Erdenet', 'Darkhan', 'Choibalsan'], 'geography'),
 ('What is the capital of Eritrea?', 'Asmara', ['Massawa', 'Keren', 'Assab'], 'geography'),
 ('What is the capital of Burkina Faso?', 'Ouagadougou', ['Bobo-Dioulasso', 'Koudougou', 'Banfora'], 'geography'),
 ('What is the capital of Slovenia?', 'Ljubljana', ['Maribor', 'Celje', 'Kranj'], 'geography'),
 ("Who painted 'The Night Watch'?", 'Rembrandt', ['Johannes Vermeer', 'Frans Hals', 'Peter Paul Rubens'], 'art_literature_ancient'),
 ("Who painted 'Guernica'?", 'Pablo Picasso', ['Salvador Dali', 'Joan Miro', 'Francisco Goya'], 'art_literature_ancient'),
 ("Who painted 'The Birth of Venus'?", 'Sandro Botticelli', ['Titian', 'Raphael', 'Michelangelo'], 'art_literature_ancient'),
 ('The Terracotta Army was built for the tomb of which Chinese emperor?', 'Qin Shi Huang', ['Emperor Wu of Han', 'Tang Taizong', 'Kublai Khan'], 'art_literature_ancient'),
 ('The Minoan civilization was centered on which island?', 'Crete', ['Cyprus', 'Sicily', 'Rhodes'], 'art_literature_ancient'),
 ('Who deciphered Linear B, the script of Mycenaean Greece?', 'Michael Ventris', ['Jean-Francois Champollion', 'Arthur Evans', 'Henry Rawlinson'], 'art_literature_ancient'),
 ('The Rosetta Stone bears inscriptions in ancient Egyptian hieroglyphs, Demotic, and which other script?', 'Ancient Greek', ['Latin', 'Aramaic', 'Coptic'], 'art_literature_ancient'),
 ("Who wrote the novel 'Don Quixote'?", 'Miguel de Cervantes', ['Lope de Vega', 'Federico Garcia Lorca', 'Francisco de Quevedo'], 'art_literature_ancient'),
 ("Tang sancai ('three-colour') glazed pottery was produced during which Chinese dynasty?", 'Tang dynasty', ['Han dynasty', 'Song dynasty', 'Ming dynasty'], 'art_literature_ancient'),
 ('Which ancient culture of Mesoamerica is known for carving colossal stone heads?', 'The Olmec', ['The Maya', 'The Toltec', 'The Zapotec'], 'art_literature_ancient'),
 ("Who wrote the epic poem 'Paradise Lost'?", 'John Milton', ['John Donne', 'Edmund Spenser', 'Alexander Pope'], 'art_literature_ancient'),
 ("Who wrote the Russian novel 'Dead Souls'?", 'Nikolai Gogol', ['Leo Tolstoy', 'Fyodor Dostoevsky', 'Ivan Turgenev'], 'art_literature_ancient'),
 ('Who was the first person to receive the Nobel Prize in Literature, in 1901?', 'Sully Prudhomme', ['Rudyard Kipling', 'Rabindranath Tagore', 'Maurice Maeterlinck'], 'figures'),
 ('Who received the Nobel Prize in Physics in 1921 for his discovery of the law of the photoelectric effect?', 'Albert Einstein', ['Max Planck', 'Niels Bohr', 'Robert Millikan'], 'figures'),
 ('Who shared the 1903 Nobel Prize in Physics with Pierre and Marie Curie?', 'Henri Becquerel', ['Ernest Rutherford', 'Wilhelm Rontgen', 'J. J. Thomson'], 'figures'),
 ('Who was the first woman to win the Nobel Prize in Physics?', 'Marie Curie', ['Maria Goeppert Mayer', 'Donna Strickland', 'Lise Meitner'], 'figures'),
 ('Rosalind Franklin is best known for producing X-ray images that helped reveal the structure of which molecule?', 'DNA', ['Insulin', 'Hemoglobin', 'RNA polymerase'], 'figures'),
 ('Who was the first Secretary-General of the United Nations?', 'Trygve Lie', ['Dag Hammarskjold', 'U Thant', 'Kurt Waldheim'], 'figures'),
 ('Which Holy Roman Emperor was crowned by Pope Leo III on Christmas Day in the year 800?', 'Charlemagne', ['Otto I', 'Frederick Barbarossa', 'Charles V'], 'figures'),
 ('Who was the longest-reigning British monarch before Queen Elizabeth II?', 'Queen Victoria', ['George III', 'Henry III', 'Edward III'], 'figures'),
 ('Who was the first Emperor of Rome?', 'Augustus', ['Julius Caesar', 'Nero', 'Tiberius'], 'figures'),
 ('Which scientist won Nobel Prizes in both Physics (1956) and Chemistry (1972)?', 'John Bardeen', ['Linus Pauling', 'Marie Curie', 'Frederick Sanger'], 'figures'),
 ('Linus Pauling won the Nobel Prize in Chemistry and which other Nobel Prize?', 'Nobel Peace Prize', ['Nobel Prize in Physics', 'Nobel Prize in Physiology or Medicine', 'Nobel Prize in Literature'], 'figures'),
 ('Which queen of ancient Egypt was the last active ruler of the Ptolemaic Kingdom?', 'Cleopatra VII', ['Nefertiti', 'Hatshepsut', 'Arsinoe II'], 'figures'),
]

def code(snippet):
    return "What does this Python code print?\n\n" + snippet.strip("\n") + "\n"

COMP = [
 (code("""
x = [1, 2, 3, 4]
print(x[1:3])
"""), "[2, 3]", ["[1, 2]", "[2, 3, 4]", "[1, 2, 3]"], "python"),
 (code("""
print(len("hello"))
"""), "5", ["4", "6", "1"], "python"),
 (code("""
s = 0
for i in range(4):
    s += i
print(s)
"""), "6", ["10", "4", "3"], "python"),
 (code("""
d = {"a": 1, "b": 2}
d["a"] = 5
print(d["a"])
"""), "5", ["1", "2", "6"], "python"),
 (code("""
print("abc"[::-1])
"""), "cba", ["abc", "bac", "cab"], "python"),
 (code("""
a = [1, 2]
a.append(3)
print(len(a))
"""), "3", ["2", "4", "1"], "python"),
 (code("""
def f(x):
    return x * 2
print(f(3) + f(1))
"""), "8", ["6", "4", "7"], "python"),
 (code("""
x = 7
if x > 5:
    print("yes")
else:
    print("no")
"""), "yes", ["no", "7", "None"], "python"),
 (code("""
print(2 ** 3)
"""), "8", ["6", "9", "5"], "python"),
 (code("""
nums = [3, 1, 2]
nums.sort()
print(nums[0])
"""), "1", ["3", "2", "0"], "python"),
 (code("""
print(list(range(2, 6)))
"""), "[2, 3, 4, 5]", ["[2, 3, 4, 5, 6]", "[1, 2, 3, 4, 5]", "[2, 4]"], "python"),
 (code("""
x = [10, 20, 30]
print(x[-1])
"""), "30", ["10", "20", "-1"], "python"),
 (code("""
s = "a,b,c"
print(s.split(",")[1])
"""), "b", ["a", "c", "a,b"], "python"),
 (code("""
total = 1
for i in range(1, 4):
    total *= i
print(total)
"""), "6", ["3", "24", "4"], "python"),
 (code("""
print(bool([]))
"""), "False", ["True", "[]", "None"], "python"),
 (code("""
a = {1, 2, 2, 3}
print(len(a))
"""), "3", ["4", "2", "1"], "python"),
 (code("""
print(7 // 2)
"""), "3", ["3.5", "4", "2"], "python"),
 (code("""
print(17 % 5)
"""), "2", ["3", "5", "1"], "python"),
 (code("""
words = ["cat", "dog", "bird"]
print(words[1].upper())
"""), "DOG", ["CAT", "BIRD", "dog"], "python"),
 (code("""
x = 3
x += 4
x *= 2
print(x)
"""), "14", ["11", "10", "7"], "python"),
 (code("""
def greet(name="world"):
    return "hi " + name
print(greet())
"""), "hi world", ["hi name", "world", "hi"], "python"),
 (code("""
print([i * i for i in range(4)])
"""), "[0, 1, 4, 9]", ["[1, 4, 9, 16]", "[0, 1, 2, 3]", "[1, 4, 9]"], "python"),
 (code("""
d = {"x": 10, "y": 20}
print(d.get("z", 0))
"""), "0", ["None", "KeyError", "20"], "python"),
 (code("""
s = "hello"
count = 0
for ch in s:
    if ch == "l":
        count += 1
print(count)
"""), "2", ["1", "3", "5"], "python"),
 # math / formulas
 ("What is 15% of 80?", "12", ["15", "8", "10"], "math"),
 ("Solve for x: 2x + 6 = 14.", "4", ["3", "5", "8"], "math"),
 ("A car travels 60 km in 1.5 hours. What is its average speed?", "40 km/h", ["90 km/h", "30 km/h", "45 km/h"], "math"),
 ("What is 7 * 8 - 6?", "50", ["56", "14", "48"], "math"),
 ("A triangle has a base of 10 and a height of 4. What is its area?", "20", ["40", "14", "24"], "math"),
 ("What is the square root of 144?", "12", ["14", "72", "16"], "math"),
 ("Solve for x: x / 3 = 9.", "27", ["3", "12", "6"], "math"),
 ("Force equals mass times acceleration. If the mass is 5 kg and the acceleration is 3 m/s^2, what is the force?", "15 N", ["8 N", "2 N", "1.67 N"], "math"),
 ("What is 3 to the power of 4?", "81", ["12", "64", "27"], "math"),
 ("What is the sum of the interior angles of a triangle?", "180 degrees", ["360 degrees", "90 degrees", "270 degrees"], "math"),
 ("If y = 3x - 2 and x = 4, what is y?", "10", ["12", "14", "8"], "math"),
 ("What is 25% of 200?", "50", ["25", "75", "100"], "math"),
 ("Kinetic energy equals (1/2) * m * v^2. If m = 2 kg and v = 3 m/s, what is the kinetic energy?", "9 J", ["6 J", "18 J", "3 J"], "math"),
 ("What number comes next in the sequence 2, 4, 8, 16, ...?", "32", ["24", "20", "18"], "math"),
 ("A rectangle is 8 units long and 5 units wide. What is its perimeter?", "26", ["40", "13", "30"], "math"),
 ("Solve for x: 5x = 45.", "9", ["8", "5", "40"], "math"),
 # logic
 ("All cats are mammals. Tom is a cat. What must be true about Tom?", "Tom is a mammal", ["Tom is a reptile", "Tom is not a mammal", "Nothing can be concluded"], "logic"),
 ("If it is raining, then the ground is wet. The ground is not wet. What follows?", "It is not raining", ["It is raining", "The ground is wet", "Nothing follows"], "logic"),
 ("In Boolean logic, what is the value of NOT (True AND False)?", "True", ["False", "Undefined", "Both True and False"], "logic"),
 ("All bloops are razzies. All razzies are lazzies. What must be true?", "All bloops are lazzies", ["All lazzies are bloops", "No bloops are lazzies", "Some bloops are not razzies"], "logic"),
 ("If P is True and Q is False, what is the value of (P OR Q)?", "True", ["False", "Undefined", "Neither"], "logic"),
 ("Exactly one of A and B is true. A is true. What is B?", "False", ["True", "Both true and false", "Cannot be determined"], "logic"),
 ("No reptiles are mammals. Snakes are reptiles. What must be true about snakes?", "Snakes are not mammals", ["Snakes are mammals", "Snakes are birds", "Nothing can be concluded"], "logic"),
 ("If P is False and Q is False, what is the value of (P AND Q)?", "False", ["True", "Undefined", "Both"], "logic"),
]

LETTERS = "ABCD"

def assign(items, track, seed):
    assert len(items) == 48, (track, len(items))
    rng = random.Random(seed)
    targets = list(LETTERS) * 12
    rng.shuffle(targets)
    out = []
    for i, ((q, correct, distractors, cat), letter) in enumerate(zip(items, targets)):
        assert len(distractors) == 3 and correct not in distractors
        ds = list(distractors)
        rng.shuffle(ds)
        choices = {}
        di = 0
        for L in LETTERS:
            if L == letter:
                choices[L] = correct
            else:
                choices[L] = ds[di]; di += 1
        out.append({"id": f"{track}_{i+1:02d}", "track": track, "category": cat,
                    "question": q, "choices": choices, "answer": letter})
    return out

bench = assign(MEM, "memory", 20261226) + assign(COMP, "computation", 20261227)
from collections import Counter
for t in ["memory", "computation"]:
    print(t, Counter(b["answer"] for b in bench if b["track"] == t), Counter(b["category"] for b in bench if b["track"] == t))
out_path = HERE / "benchmark_rebuilt.json"
json.dump(bench, open(out_path, "w"), indent=2, ensure_ascii=False)
print("wrote", len(bench), "items to", out_path)
print("committed benchmark.json was left unchanged")
