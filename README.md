# Berylll

A Ruby library for lattice basis reduction.

> **NOTE:** This project is currently under active development. APIs and internal structures are subject to breaking changes before a stable release.

## Features

Currently implemented:

- **Lattice Basis (`Berylll::Basis`)**
  - swap two basis vectors (`swap`)
  - deep-insert basis vectors (`deep_insertion`)
  - compute inner-product of two basis vectors (`inner_product`)
  - compute squared norm of a basis vector (`squared_norm`)
- **GSO (`Berylll::GSO`)**
  - Modified Gram-Schmidt (MGS) with re-orthogonalization
  - Incremental GSO updates for `swap` and `axpy`
  - GSA slope computation (`slope` / `gsa_slope` / `sl`)
  - The shortest vector enumeration (`enumerate`)
- **LLL Reduction (`Berylll::LLL`)**
  - Standard LLL lattice basis reduction (`reduce`)
  - Step-by-step iteration support via Ruby blocks (`each`)
- **DeepLLL Reduction** (`Berylll::DeepLLL`)
  - Standard DeepLLL lattice basis reduction (`reduce`)
  - Step-by-Step iteration support via Ruby blocks (`each`)

## Installation

This gem is not yet published on RubyGems.org. To use it from GitHub, add the under line to your application's `Gemfile`:

```Ruby
gem "berylll", github: "satoshin-des/berylll"
```

Then execute:

```bash
bundle install
```

Or clone this repository to local

```bash
$ git clone https://github.com/satoshin-des/berylll
$ cd berylll
$ bin/setup
```

## Usage

### LLL Reduction

```Ruby
require "berylll"

# Initialize a lattice basis
rows = [
  [1, 1, 1],
  [-1, 0, 2],
  [3, 5, 6]
]

basis = Berylll.basis(rows)
gso = Berylll.gso(basis)
gso.compute

lll = Berylll.lll(basis, gso, 0.99)
lll.reduce

puts basis.get_basis
```


You can also pass a block to `reduce` or `each` to inspect intermediate states at each steps

```Ruby
lll.reduce do |c_basis, c_gso|
  puts c_gso.slope
end
```

### DeepLLL Reduction

```Ruby
require "berylll"

# Initialize a lattice basis
rows = [
  [1, 1, 1],
  [-1, 0, 2],
  [3, 5, 6]
]

basis = Berylll.basis(rows)
gso = Berylll.gso(basis)
gso.compute

deep = Berylll.deep_lll(basis, gso, 0.99)
deep.reduce

puts basis.get_basis
```


You can also pass a block to `reduce` or `each` to inspect intermediate states at each steps

```Ruby
deep.reduce do |c_basis, c_gso|
  puts c_gso.slope
end
```

## Roadmap

Planned features and improvements
- Implement PotLLL / BKZ / DeepBKZ reductions and more algorithms
- Performance optimization

## License

This gem is available as open source under the MIT license.
