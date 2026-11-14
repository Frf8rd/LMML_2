bits = "1010000001011100100"

pad = bits + "0" * (-len(bits) % 5)          # completeaza cu 0 pana la multiplu de 5
word = "".join(chr(int(pad[i:i + 5], 2) + 64) for i in range(0, len(pad), 5))  # A=1 ... Z=26

print("SIGMOID_" + word)
