# frozen_string_literal: true

require 'matrix'

module Berylll
  class Basis
    include Enumerable

    def initialize(rows)
      # Tests if the input data is empty or not
      if rows.empty? or rows[0].empty?
        raise ArgumentError, "pssed array is empty"
      end

      # Tests if the row vectors in the input data are equal or not
      unless rows.all? { |row| row.length == rows[0].length }
        raise ArgumentError, "the dimension of passed array is not equal"
      end
      
      # Tests if the data has non-numeric elements ot not
      unless rows.all? { |row| row.all? { |val| val.is_a?(Numeric) } }
        raise TypeError, "the data has non-numeric elements"
      end
      
      # Tests if the data has complex elements or not
      if rows.any? { |row| row.any? { |val| val.is_a?(Complex) } }
        raise TypeError, "the data has complex elements"
      end

      if Matrix[*rows].rank < rows.size
        raise ArgumentError, "the input vectors are linearly dependent #{Matrix[*rows]}"
      end

      @rows = rows.map{ |row| row.dup.freeze }
      @rank = @rows.size
    end

    def [](idx)
      @rows[idx]
    end

    def each(&block)
      @rows.each(&block)
    end
    
    # Swaps two basis vectors
    #
    # == Arguments
    # [Integer] index
    # [Integer] index
    #
    # == Returns
    # [Basis] the swaped basis with basis[0] and basis[1]
    #
    # == Exception
    # [ArgumentError] Occurs if the input index is out of range
    def swap(i, j)
      unless (0 <= i and i < @rank) and (0 <= j and j < @rank)
        raise ArgumentError, "index is out of range"
      end

      return self if i == j

      @rows[i], @rows[j] = @rows[j], @rows[i]
      
      self
    end

    # Applies deep-insertion
    #
    # == Arguments
    # [Integer] index
    # [Integer] index
    #
    # == Returns
    # [Basis] Deep-inserted basis
    #
    # == Exception
    # [ArgumentError] Occurs if the index is out of range
    def deep_insertion(i, k)
      unless ((0 <= i and i < @rank) and (0 <= k and k < @rank)) and (k >= i)
        raise ArgumentError, "index is out of range"
      end

      return self if i == k

      t = @rows[k]
      k.downto(i + 1) do |j|
        @rows[j] = @rows[j - 1]
      end
      @rows[i] = t

      self
    end
    
    # Compute the inner product of two basis vector
    #
    # == Arguments
    # [Integer] index
    # [Integer] index
    #
    # == Returns
    # [Integer] inner product of two basis vectors basis[i] and basis[j]
    def inner_product(i, j)
      sum = 0
      
      @rows[0].size.times { |k| sum += @rows[i][k] * @rows[j][k] }

      sum
    end
    
    # Compute the squared-norm of the basis vector
    #
    # == Arguments
    # [Integer] index
    #
    # == Returns
    # [Integer] squared norm of the basis vector basis[i]
    def squared_norm(i)
      sum = 0

      @rows[0].size.times { |k| sum += @rows[i][k] * @rows[i][k] }

      sum
    end
  end
end
