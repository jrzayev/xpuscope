/^@ns\[/ { n = 0; next }
/^    /  { sub(/^ +/, ""); frame[++n] = $0; next }
/^, .*\]: [0-9]+$/ {
	value = $NF
	name = $0
	sub(/^, /, "", name)
	sub(/\]: [0-9]+$/, "", name)
	line = ""
	for (i = n; i > 0; i--)
		line = line frame[i] ";"
	print line "[GPU]" name, int(value / 1000)
}
