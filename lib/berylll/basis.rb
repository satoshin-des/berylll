# frozen_string_literal: true

require 'matrix'

module Berylll
  class Basis
    include Enumerable

    def initialize(rows)
      if rows == nil
        raise TypeError, "Matrix or Array expected, got nil"
      end

      @rows = Matrix[*rows]

      if @rows.column_count == 0 or @rows.row_count == 0
        raise ArgumentError, "the input data is invalid"
      end
      
      # Tests if the input vectors are linearly independent or not
      if @rows.rank < @rows.row_count
        raise ArgumentError, "the input vectors are linearly dependent"
      end
      
      # Tests if the data has non-numeric elements ot not
      unless @rows.all?(Numeric)
        raise TypeError, "Numeric matrix expected"
      end
      
      # Tests if the data has complex elements or not
      if @rows.any?(Complex)
        raise TypeError, "Real matrix expected, got complex matrix"
      end

      @rank = @rows.rank
    end

    def [](idx)
      @rows.row(idx)
    end

    def each(&block)
      @rows.row_vectors.each(&block)
    end
    
    def get_basis
      @rows
    end

    def rank
      @rank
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

      @rows[i, 0..-1], @rows[j, 0..-1] = @rows.row(j), @rows.row(i)
      
      self
    end
    
    # Applies that b[i] <- b[i] - q * b[j]
    #
    # == Arguments
    # [Numeric] coefficiet
    # [Integer] index
    # [Integer] index
    #
    # == Exception
    # [ArgumentError] Occurs if index is out of range or two indices are same
    # [TypeError] Occurs if the values whose classes are not Integer passed
    def axpy(q, j, i)
      unless (0 <= i && i < @rank) && (0 <= j && j < @rank)
        raise ArgumentError, "index is out of range"
      end
      
      if i == j
        raise ArgumentError, "indices i and j must not be same"
      end

      unless q.is_a?(Integer) && i.is_a?(Integer) && j.is_a?(Integer)
        raise TypeError, "Integer expected, got #{q.class}"
      end
      
      for k in 0..(@rows.column_count - 1) do
        @rows[i, k] += q * @rows[j, k]
      end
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

      t = @rows.row(k)
      k.downto(i + 1) do |j|
        @rows[j, 0..-1] = @rows.row(j - 1)
      end
      @rows[i, 0..-1] = t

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
      
      @rows.column_count.times { |k| sum += @rows[i, k] * @rows[j, k] }

      sum
    end
    alias dot inner_product
    
    # Compute the squared-norm of the basis vector
    #
    # == Arguments
    # [Integer] index
    #
    # == Returns
    # [Integer] squared norm of the basis vector basis[i]
    def squared_norm(i)
      sum = 0

      @rows.column_count.times { |k| sum += @rows[i, k] * @rows[i, k] }

      sum
    end
    alias sq_norm squared_norm
  end
end
