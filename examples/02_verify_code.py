"""Example: verify that generated code actually runs."""
from oracle import Oracle

oracle = Oracle(client=None)

llm_output = """
Here are two solutions to the FizzBuzz problem:

The correct one:
```python
for i in range(1, 16):
    if i % 15 == 0: print("FizzBuzz")
    elif i % 3 == 0: print("Fizz")
    elif i % 5 == 0: print("Buzz")
    else: print(i)
```

But here's a broken one with a SyntaxError:
```python
def broken(x:
    return x + 1
```

And one that raises NameError at runtime:
```python
print(undefined_variable + 1)
```
"""

result = oracle.verify(llm_output, mode="code")

print(f"Summary: {result.summary}\n")
for r in result.claims:
    print(f"  verdict={r.verdict.value:11} confidence={r.confidence:.2f}")
    print(f"  evidence: {r.evidence[:120]}\n")
